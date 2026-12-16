"""Recompute per-request ITL and pooled event gaps from the S4000 measurements."""

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(name):
    return [
        json.loads(s) for s in (ROOT / name).read_text(encoding="utf8").splitlines()
    ]


def read_groups():
    refs = {
        r["task"]: r["output_sha256"]
        for r in read_jsonl("measurements/clean-build.jsonl")
    }
    grouped = defaultdict(list)
    for row in read_jsonl("measurements/hybrid.jsonl"):
        name = row["profile"]
        matches = refs[row["task"]] == row["output_sha256"]
        if matches == name.startswith("reject-"):
            raise ValueError(f"Unexpected output digest in {name}")
        if row["idx"] != len(grouped[name]) + 1:
            raise ValueError(f"Unexpected order in {name}")
        grouped[name].append(row)
    return grouped


def intervals(row):
    if (row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]) != (
        34,
        32,
        0,
    ):
        raise ValueError("Unexpected token counts")
    stamps = row["timestamps_relative_s"]
    if len(stamps) != 32 or any(not math.isfinite(s) or s <= 0 for s in stamps):
        raise ValueError("Invalid text event timestamps")
    gaps = [1000 * (b - a) for a, b in zip(stamps, stamps[1:])]
    if min(gaps) < 0 or sum(gaps) <= 0:
        raise ValueError("Inconsistent timebase")
    return gaps


def summarize(rows):
    per_request = [intervals(r) for r in rows]
    means = [statistics.mean(gaps) for gaps in per_request]
    pooled = sorted(gap for gaps in per_request for gap in gaps)
    return (
        statistics.median(means),
        pooled[math.ceil(0.95 * len(pooled)) - 1],
        statistics.median(1000 / value for value in means),
    )


def main():
    print(
        "profile           subset  count   ITL ms  p95 gap ms     tok/s   decode GB read"
    )
    for name, rows in read_groups().items():
        if name.startswith("reject-"):
            print(f"{name:17} excluded after an output difference")
            continue
        # Only the two eight-request runs used the four-pair X/Y sequence.
        windows = [("all", rows), ("tail", rows[-4:] if len(rows) == 8 else rows[-3:])]
        for label, sample in windows:
            mean_itl, p95, rate = summarize(sample)
            read = [r.get("read_decode_bytes") for r in sample]
            io = "unavailable" if None in read else f"{sum(read) / 1e9:.3f}"
            print(
                f"{name:17} {label:6} {len(sample):6d} {mean_itl:8.2f} "
                f"{p95:11.2f} {rate:9.2f} {io:16}"
            )


if __name__ == "__main__":
    main()
