"""Measure single-slot cold long-to-code trials on a disposable Linux server.

Outputs contain hashes and relative timings only. Optional windows contain
absolute monotonic clocks and must remain local and private.
"""

import argparse
import csv
import json
import os
from contextlib import ExitStack
from pathlib import Path
import time

from agentx_pair import send
from agentx_slot import idle
from bench import ReadCounter
from continuation import restore
import append_inputs
import first_cases
import fresh_cycle_cases
import fresh_compute_cases
import fresh_early_cases
import fresh_helper_case
import fresh_io_cases
import fresh_pass_cases
import fresh_rattle_cases
import fresh_reserve_cases
import fresh_spec_cases
import fresh_verify_cases
import fresh_wait_cases
import fresh_switch_cases
import transfer_cases
from switch_trials import check_usage, faults, workloads as switch_workloads

CASE_IDS = {f"{prefix}{i:02}" for prefix in "dh" for i in range(1, 13)}


def cgroup_stats():
    """Read the current cgroup's CPU counters without changing its settings."""
    values = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return (
        time.perf_counter_ns(),
        *(int(values[k]) for k in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec")),
    )


def quota_values(first, last):
    sample_ns, used, periods, throttled, delay = [b - a for a, b in zip(first, last)]
    if sample_ns <= 0 or min(used, periods, throttled, delay) < 0:
        raise ValueError("invalid cgroup interval")
    return (
        round(sample_ns / 1e6, 3),
        round(used / 1e3, 3),
        round(1e3 * used / sample_ns, 3),
        periods,
        throttled,
        round(delay / 1e3, 3),
    )


def workloads(schedule, cases, slot, append_file=None):
    allowed = {
        "L",
        "C",
        *CASE_IDS,
        *transfer_cases.CASES,
        *fresh_switch_cases.CASES,
        *fresh_cycle_cases.CASES,
        *fresh_compute_cases.CASES,
        *fresh_io_cases.CASES,
        *fresh_pass_cases.CASES,
        *fresh_rattle_cases.CASES,
        *fresh_reserve_cases.CASES,
        *fresh_spec_cases.CASES,
        *fresh_verify_cases.CASES,
        *fresh_wait_cases.CASES,
        *fresh_early_cases.CASES,
        "q03",
        *append_inputs.KEYS,
    }
    if not schedule or any(k not in allowed for k in schedule):
        raise ValueError("unknown workload in single-slot schedule")
    legacy = [k for k in schedule if k in ("L", "C")]
    data = switch_workloads(legacy, cases, slot) if legacy else {}
    tails = set(schedule) & append_inputs.KEYS
    if tails:
        if not slot or not slot.is_file() or slot.is_symlink():
            raise ValueError("append probes require a trusted local snapshot")
        data.update(append_inputs.load(append_file, tails))
    for key in dict.fromkeys(schedule):
        if key in CASE_IDS:
            data[key] = [first_cases.payload(key)]
        elif key in transfer_cases.CASES:
            data[key] = [transfer_cases.payload(key)]
        elif key in fresh_switch_cases.CASES:
            data[key] = [fresh_switch_cases.payload(key)]
        elif key in fresh_cycle_cases.CASES:
            data[key] = [fresh_cycle_cases.payload(key)]
        elif key in fresh_compute_cases.CASES:
            data[key] = [fresh_compute_cases.payload(key)]
        elif key in fresh_io_cases.CASES:
            data[key] = [fresh_io_cases.payload(key)]
        elif key in fresh_pass_cases.CASES:
            data[key] = [fresh_pass_cases.payload(key)]
        elif key in fresh_rattle_cases.CASES:
            data[key] = [fresh_rattle_cases.payload(key)]
        elif key in fresh_reserve_cases.CASES:
            data[key] = [fresh_reserve_cases.payload(key)]
        elif key in fresh_wait_cases.CASES:
            data[key] = [fresh_wait_cases.payload(key)]
        elif key in fresh_verify_cases.CASES:
            data[key] = [fresh_verify_cases.payload(key)]
        elif key in fresh_spec_cases.CASES:
            data[key] = [fresh_spec_cases.payload(key)]
        elif key in fresh_early_cases.CASES:
            data[key] = [fresh_early_cases.payload(key)]
        elif key == "q03":
            data[key] = [fresh_helper_case.payload()]
    return data


def validate(kind, row, payload, allow_ram_cache):
    if kind in ("L", "C"):
        check_usage(kind, row, payload, allow_ram_cache)
        return
    if kind in append_inputs.KEYS:
        if (
            row["cached_tokens"] != append_inputs.PREFIX
            or row["prompt_tokens"] != append_inputs.PREFIX + int(kind[1:])
            or row["completion_tokens"] != 48
            or row["events"] != 48
            or len(row["content_ns"]) != 48
        ):
            raise ValueError("unexpected appended input, cache reuse or output")
        return
    n = row["completion_tokens"]
    if (
        row["cached_tokens"] != 0
        or not 2 <= n <= 128
        or row["events"] != n
        or len(row["content_ns"]) != n
    ):
        raise ValueError("unexpected coding output or reuse")


def run(args):
    if not 0 < args.port <= 65535 or args.pid <= 0 or not 1 <= args.timeout <= 3600:
        raise ValueError("invalid port, pid or timeout")
    order = args.schedule.split(",")
    cases = workloads(order, args.cases, args.slot, getattr(args, "append_file", None))
    counter = ReadCounter(args.pid)
    os.umask(0o077)
    with ExitStack() as files:
        out = files.enter_context(args.out.open("x", encoding="utf8"))
        side = windows = None
        quota = None
        if getattr(args, "quota", None):
            quota = files.enter_context(args.quota.open("x", encoding="utf8", newline=""))
            quota_writer = csv.writer(quota, lineterminator="\n")
            quota_writer.writerow(
                "trial,workload,index,ms,cpu_ms,cores,periods,throttled,throttled_ms".split(",")
            )
        if args.faults:
            side = files.enter_context(args.faults.open("x", encoding="utf8", newline=""))
            writer = csv.writer(side, lineterminator="\n")
            writer.writerow(
                (
                    "trial",
                    "workload",
                    "index",
                    "prefill_minor",
                    "prefill_major",
                    "decode_minor",
                    "decode_major",
                )
            )
        if args.private_windows:
            windows = files.enter_context(args.private_windows.open("x", encoding="utf8"))
        for trial, kind in enumerate(order):
            idle(args.port)
            origin = time.perf_counter_ns()
            before = counter()
            needs_restore = kind == "L" or kind in append_inputs.KEYS
            restore_ms = restore(args.port, args.slot, 132270) if needs_restore else 0.0
            slot_bytes = counter() - before
            for index, payload in enumerate(cases[kind], 1):
                opening = faults(args.pid) if side else None
                before = counter()
                first = []

                def mark():
                    first.append(
                        (
                            counter(),
                            faults(args.pid) if side else None,
                            cgroup_stats() if quota else None,
                        )
                    )

                marker = getattr(args, "meter_dir", None)
                if marker:
                    if not marker.is_dir() or marker.is_symlink():
                        raise ValueError("expected a private directory for operator traces")
                    marker = marker / "trace"
                    if marker.is_symlink():
                        raise ValueError("invalid marker")
                    marker.write_text(str(1000 * args.epoch + 10 * trial + index))
                start, row, _ = send(args.port, payload, timeout=args.timeout, on_first_text=mark)
                wall = time.perf_counter_ns() - origin
                after = counter()
                if marker:
                    marker.write_text("0")
                if len(first) != 1:
                    raise ValueError("missing first-content read counter")
                first_bytes, middle, opened = first[0]
                if quota:
                    closing = cgroup_stats()
                    quota_writer.writerow([trial, kind, index, *quota_values(opened, closing)])
                    quota.flush()
                    row["quota_window_ns"] = closing[0] - opened[0]
                if side:
                    end = faults(args.pid)
                    writer.writerow(
                        [
                            trial,
                            kind,
                            index,
                            middle[0] - opening[0],
                            middle[1] - opening[1],
                            end[0] - middle[0],
                            end[1] - middle[1],
                        ]
                    )
                    side.flush()
                row.update(
                    trial=trial,
                    index=index,
                    epoch=args.epoch + trial,
                    workload=kind,
                    mode=args.mode,
                    read_bytes=after - before,
                    prefill_bytes=first_bytes - before,
                    decode_bytes=after - first_bytes,
                    restore_ms=restore_ms,
                    slot_read_bytes=slot_bytes,
                    issue_offset_ns=start - origin,
                    through_body_ns=wall,
                )
                validate(kind, row, payload, args.allow_ram_cache)
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")),
                    file=out,
                    flush=True,
                )
                if windows:
                    times = row["content_ns"]
                    print(
                        args.out.stem,
                        trial,
                        kind,
                        index,
                        start + times[0],
                        start + times[-1],
                        file=windows,
                        flush=True,
                    )
    idle(args.port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--slot", type=Path)
    parser.add_argument("--append-file", type=Path, help="local append_inputs.py output")
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--mode", default="automatic")
    parser.add_argument("--allow-ram-cache", action="store_true")
    parser.add_argument("--faults", type=Path)
    parser.add_argument(
        "--quota", type=Path, help="optional cgroup v2 CPU deltas from first text to body"
    )
    parser.add_argument("--private-windows", type=Path, help="local/private absolute-clock windows")
    parser.add_argument(
        "--meter-dir",
        type=Path,
        help="local/private operator trace directory, cycles builds only",
    )
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
