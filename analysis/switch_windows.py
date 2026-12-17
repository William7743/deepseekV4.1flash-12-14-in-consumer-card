"""Summarize complete offline switching phases without excluding any requests.

Clock offsets are relative to each trial's start. Through-body is an absolute
offset on that clock. The client snapshots slot reads before sending the first
request. These bytes and the restore duration appear on both long receipts.
Count them once on index 1. Each request's disjoint read counters cover the
period before and after its first content event.
"""

import argparse
import json
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from continuation_pairs import MATCH_FIELDS, metrics, read_jsonl, validate_row


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FILES = {
    "C": ROOT / "measurements/residency/fixed/code.jsonl",
    "L": ROOT / "measurements/continuation/guarded/long.jsonl",
}
TRANSFER = {"P": "lru", "S": "sql", "X": "tests"}
WORKLOADS = {"C": (1,), "L": (1, 2), **{task: (1,) for task in TRANSFER}}
EXTRA_COUNTS = (
    "slot_read_bytes", "prefill_bytes", "decode_bytes", "issue_offset_ns", "through_body_ns",
)


@lru_cache(maxsize=1)
def references():
    """Load the first public receipt for each workload and request index."""
    result = {}
    for workload, path in REFERENCE_FILES.items():
        for row in read_jsonl(path):
            index = row["index"]
            key = workload, index
            if index in WORKLOADS[workload] and key not in result:
                validate_row(row)
                result[key] = row
            if all((workload, i) in result for i in WORKLOADS[workload]):
                break
        if not all((workload, i) in result for i in WORKLOADS[workload]):
            raise ValueError(f"missing public reference for {workload}")
    archive = list(read_jsonl(ROOT / "measurements/decode/proposals/transfer.jsonl"))
    for name, task in TRANSFER.items():
        samples = [x for x in archive if x["task"] == task and x["limit"] == 4]
        keys = {"payload_sha256": "input_sha256", "text_sha256": "output_sha256",
                "events": "text_events"}
        matches = [{k: x[keys.get(k, k)] for k in MATCH_FIELDS} for x in samples]
        if len(matches) != 3 or any(x != matches[0] for x in matches):
            raise ValueError(f"inconsistent four-proposal reference for {task}")
        result[name, 1] = matches[0]
    return result


@lru_cache(maxsize=1)
def ram_references():
    """Use the measured longer prefix only when the client labelled that run."""
    refs = {}
    for row in read_jsonl(ROOT / "measurements/continuation/guarded/confirm.jsonl"):
        if row["mode"] != "127":
            continue
        validate_row(row)
        old = refs.setdefault(row["index"], row)
        if row["cached_tokens"] != 132223 or any(row[k] != old[k] for k in MATCH_FIELDS):
            raise ValueError("inconsistent 132223 reuse reference")
    if set(refs) != {1, 2}:
        raise ValueError("incomplete 132223 reuse references")
    return refs


def validate_switch_row(row):
    """Validate protocol fields and match the immutable public receipt."""
    validate_row(row)
    workload = row.get("workload")
    if not isinstance(workload, str) or workload not in WORKLOADS:
        raise ValueError("invalid workload")
    if type(row.get("epoch")) is not int:
        raise ValueError("invalid epoch")
    for field in EXTRA_COUNTS:
        if type(row.get(field)) is not int or row[field] < 0:
            raise ValueError(f"invalid {field}")
    index = row["index"]
    if index not in WORKLOADS[workload]:
        raise ValueError(f"invalid index {index} for {workload}")
    reference = references()[workload, index]
    if workload == "L" and row["mode"] == "auto-ram" and row["cached_tokens"] == 132223:
        reference = ram_references()[index]
    differences = [field for field in MATCH_FIELDS if row[field] != reference[field]]
    if differences:
        raise ValueError(f"public reference mismatch: {', '.join(differences)}")
    if row["read_bytes"] != row["prefill_bytes"] + row["decode_bytes"]:
        raise ValueError("read_bytes must equal prefill_bytes + decode_bytes")
    if row["issue_offset_ns"] < row["restore_ms"] * 1e6:
        raise ValueError("request issued before slot restore completed")
    if row["through_body_ns"] < row["issue_offset_ns"] + row["total_ns"]:
        raise ValueError("through_body_ns precedes request total")


def _costs(rows):
    tail = [(r["total_ns"] - r["content_ns"][-1]) / 1e9 for r in rows]
    return {
        "median_after_last_text_s": statistics.median(tail),
        "max_after_last_text_s": max(tail),
        "read_bytes": sum(r["read_bytes"] for r in rows),
        "prefill_bytes": sum(r["prefill_bytes"] for r in rows),
        "decode_bytes": sum(r["decode_bytes"] for r in rows),
        "slot_read_bytes": sum(r["slot_read_bytes"] for r in rows if r["index"] == 1),
        "recorded_restore_ms": sum(r["restore_ms"] for r in rows if r["index"] == 1),
        "total_storage_bytes": sum(r["read_bytes"] + (r["slot_read_bytes"] if r["index"] == 1 else 0) for r in rows),
    }


def _trial_stats(trials):
    return {
        "trials": len(trials),
        "median_first_text_s": statistics.median(t[0]["issue_offset_ns"] / 1e9
                                                 + t[0]["content_ns"][0] / 1e9 for t in trials),
        "median_final_body_s": statistics.median(t[-1]["through_body_ns"] / 1e9 for t in trials),
        "setup_ns": sum(t[0]["issue_offset_ns"] for t in trials),
        "between_requests_ns": sum(b["issue_offset_ns"] - a["through_body_ns"]
                                   for t in trials for a, b in zip(t, t[1:])),
        "request_wall_ns": sum(r["through_body_ns"] - r["issue_offset_ns"]
                               for t in trials for r in t),
        **_costs([r for t in trials for r in t]),
    }


def summarize(rows, before=None):
    """Summarize one complete phase. Classify trials by preceding workload.

    An unknown preceding workload makes the first trial initial. A known
    different workload makes it a switch. All later trials use the previous
    trial's workload. Request indices are always reported separately.
    """
    if before is not None and before not in WORKLOADS:
        raise ValueError("unknown previous workload")
    trials = []
    current = []
    for number, row in enumerate(rows, 1):
        try:
            validate_switch_row(row)
        except ValueError as exc:
            raise ValueError(f"record {number}: {exc}") from exc
        if current and row["trial"] != current[0]["trial"]:
            trials.append(current)
            current = []
        if not current:
            if row["trial"] != len(trials):
                raise ValueError("trials must start at 0 and be consecutive in input order")
            if trials and row["epoch"] <= trials[-1][0]["epoch"]:
                raise ValueError("epochs must strictly increase between trials")
        else:
            first = current[0]
            for field in ("workload", "epoch", "mode", "restore_ms", "slot_read_bytes"):
                if row[field] != first[field]:
                    raise ValueError(f"inconsistent {field} within trial {row['trial']}")
            if row["issue_offset_ns"] < current[-1]["through_body_ns"]:
                raise ValueError("requests overlap or clocks are out of order")
        expected = WORKLOADS[row["workload"]]
        if len(current) >= len(expected) or row["index"] != expected[len(current)]:
            raise ValueError(f"invalid request order in trial {row['trial']}")
        current.append(row)
    if current:
        trials.append(current)
    if not trials:
        raise ValueError("no trials")
    groups = defaultdict(list)
    trial_groups = defaultdict(list)
    previous = before
    for trial in trials:
        workload = trial[0]["workload"]
        if len(trial) != len(WORKLOADS[workload]):
            raise ValueError(f"incomplete trial {trial[0]['trial']}")
        kind = "initial" if previous is None else "repeat" if previous == workload else "switch"
        trial_groups[workload, kind, tuple(row["cached_tokens"] for row in trial)].append(trial)
        for row in trial:
            groups[workload, row["index"], kind, row["cached_tokens"]].append(row)
        previous = workload
    requests = []
    for (workload, index, kind, cached), group in sorted(groups.items()):
        rates = [metrics([row])["median_decode_tokens_s"] for row in group]
        requests.append({
            "workload": workload, "index": index, "kind": kind, "cached_tokens": cached,
            **metrics(group), **_costs(group),
            "decode_tokens_s": rates,
            "min_decode_tokens_s": min(rates),
            "count_at_least_21": sum(rate >= 21 for rate in rates),
            "median_trial_first_text_s": statistics.median(
                (r["issue_offset_ns"] + r["content_ns"][0]) / 1e9 for r in group),
            "median_trial_through_body_s": statistics.median(r["through_body_ns"] / 1e9
                                                            for r in group),
        })
    return {
        "before": before,
        "requests": requests,
        "trials": [{"workload": workload, "kind": kind, "cached_tokens": list(cached),
                    **_trial_stats(group)}
                   for (workload, kind, cached), group in sorted(trial_groups.items())],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--before", choices=tuple(WORKLOADS))
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    args = parser.parse_args(argv)
    try:
        result = summarize(read_jsonl(args.file), args.before)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))


if __name__ == "__main__":
    main()
