"""Measure real returns from a private archived long session to uncached code.

The process on --port must be a disposable one-slot test server. A restore
replaces its slot. No prompts, route IDs, token IDs or replies are logged.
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
from continuation import load_cases, restore
from draft_transfer import body

EXTRA = {"P": "lru", "S": "sql", "X": "tests"}


def faults(pid):
    """Fields 10 and 12 of the server process stat, excluding child counts."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[7]), int(fields[9])


def workloads(schedule, cases, slot):
    if not schedule or any(x not in ("L", "C", *EXTRA) for x in schedule):
        raise ValueError("choose comma-separated L, C, P, S or X")
    data = {"C": load_cases("code", None)}
    for kind in set(schedule):
        if kind == "L":
            if (not slot or not cases or not slot.is_file() or slot.is_symlink()
                    or not cases.is_file() or cases.is_symlink()):
                raise ValueError("L needs a trusted local snapshot and the archived input file")
            data["L"] = load_cases("archived", cases)
            if [p.get("max_completion_tokens") for p in data["L"]] != [63, 44]:
                raise ValueError("wrong archive output lengths")
        elif kind in EXTRA:
            data[kind] = [json.loads(body(EXTRA[kind]))]
    return data


def check_usage(kind, row, payload, allow_ram_cache=False):
    tokens = row["completion_tokens"]
    expected = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if (tokens != expected or tokens < 2 or len(row["content_ns"]) != tokens
            or row["events"] != tokens):
        raise ValueError("unexpected number of content events or output tokens")
    if kind == "L":
        allowed = (132159, 132223) if allow_ram_cache else (132159,)
        if row["prompt_tokens"] != 132227 or row["cached_tokens"] not in allowed:
            raise ValueError("unexpected long input or reuse")
    elif row["cached_tokens"] != 0 or (kind == "C" and row["prompt_tokens"] != 55):
        raise ValueError("unexpected coding input or reuse")


def run(args):
    if not 0 < args.port <= 65535 or args.pid <= 0 or not 1 <= args.timeout <= 3600:
        raise ValueError("invalid port, pid or timeout")
    order = args.schedule.split(",")
    cases = workloads(order, args.cases, args.slot)
    counter = ReadCounter(args.pid)
    os.umask(0o077)
    with ExitStack() as files:
        f = files.enter_context(args.out.open("x", encoding="utf8"))
        side = None
        if args.faults:
            side = files.enter_context(args.faults.open("x", newline=""))
            writer = csv.writer(side, lineterminator="\n")
            writer.writerow(("trial", "workload", "index", "prefill_minor", "prefill_major",
                             "decode_minor", "decode_major"))
        for trial, kind in enumerate(order):
            idle(args.port)
            origin = time.perf_counter_ns()
            before = counter()
            ms = restore(args.port, args.slot, 132270) if kind == "L" else 0.0
            slot_bytes = counter() - before
            for index, payload in enumerate(cases[kind], 1):
                if side:
                    opening = faults(args.pid)
                before = counter()
                first = []

                def mark():
                    first.append((counter(), faults(args.pid) if side else None))

                start, row, _ = send(args.port, payload, timeout=args.timeout, on_first_text=mark)
                wall = time.perf_counter_ns() - origin
                after = counter()
                if len(first) != 1:
                    raise ValueError("missing first-content read counter")
                first_bytes, middle = first[0]
                if side:
                    end = faults(args.pid)
                    writer.writerow([trial, kind, index, middle[0]-opening[0], middle[1]-opening[1],
                                     end[0]-middle[0], end[1]-middle[1]])
                    side.flush()
                row.update(trial=trial, index=index, epoch=args.epoch + trial, workload=kind,
                           mode="auto-ram" if args.allow_ram_cache else "automatic",
                           read_bytes=after - before, prefill_bytes=first_bytes - before,
                           decode_bytes=after - first_bytes,
                           restore_ms=ms, slot_read_bytes=slot_bytes, issue_offset_ns=start - origin,
                           through_body_ns=wall)
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
                check_usage(kind, row, payload, args.allow_ram_cache)
                events = row["content_ns"]
                rate = (len(events) - 1) * 1e9 / (events[-1] - events[0])
                print(trial, kind, index, f"{events[0]/1e9:.3f} s to first text",
                      f"{rate:.3f} tok/s", f"{row['decode_bytes']/1e6:.2f} MB after first text",
                      row["text_sha256"][:10], flush=True)
    idle(args.port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--slot", type=Path)
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--epoch", type=int, default=1, help="first local trial label")
    parser.add_argument("--allow-ram-cache", action="store_true",
                        help="permit the second historical 132223-token reuse condition")
    parser.add_argument("--faults", type=Path, help="optional new CSV file for page-fault deltas")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
