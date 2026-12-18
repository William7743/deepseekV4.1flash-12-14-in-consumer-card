"""Validate and summarize the paired kernel microbenchmark CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

FIELDS = ("blocks", "pairs", "mapped", "mode", "comparisons", "differ", "median_us", "max_us")
MODES = (0, 1, 2, 3, 4, 4, 3, 2, 1, 0)
GROUPS = tuple(
    (blocks, n, mapped)
    for mapped in (0, 1)
    for n in (1, 3, 6, 10, 16, 25, 36)
    for blocks in (20, 9)
)


def summarize_twin_kernel(path):
    """Return validated group timings and mode-0-relative speedups."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV header")
        rows = list(reader)
    if len(rows) != len(GROUPS) * len(MODES):
        raise ValueError(f"expected {len(GROUPS) * len(MODES)} rows, got {len(rows)}")
    groups = []
    optimized_only = 0
    for index, (blocks, n, mapped) in enumerate(GROUPS):
        expected = 2 * n * (2304 if blocks == 20 else 5120)
        timings = {mode: [] for mode in range(5)}
        for offset, mode in enumerate(MODES):
            row = rows[index * len(MODES) + offset]
            line = index * len(MODES) + offset + 2
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("wrong field count")
                key = tuple(int(row[field]) for field in FIELDS[:4])
                count, differ = int(row["comparisons"]), int(row["differ"])
                duration, maximum = float(row["median_us"]), float(row["max_us"])
                if key != (blocks, n, mapped, mode):
                    raise ValueError(f"unexpected key {key}")
                if count != expected or differ != 0:
                    raise ValueError("invalid comparison count or nonzero differ")
                if not (
                    math.isfinite(duration) and math.isfinite(maximum) and 0 < duration <= maximum
                ):
                    raise ValueError("invalid timing")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"line {line}: {exc}") from exc
            timings[mode].append(duration)
            if mode:
                optimized_only += count
        times = {mode: median(values) for mode, values in timings.items()}
        groups.append(
            {
                "blocks": blocks,
                "pairs": n,
                "mapped": mapped,
                "median_us": times,
                "speedup": {mode: times[0] / times[mode] for mode in range(1, 5)},
            }
        )
    ranges = []
    for blocks in (20, 9):
        for mapped in (0, 1):
            selected = [g for g in groups if g["blocks"] == blocks and g["mapped"] == mapped]
            speeds = [g["speedup"][1] for g in selected]
            durations = [g["median_us"][1] for g in selected]
            ranges.append(
                {
                    "blocks": blocks,
                    "mapped": mapped,
                    "mode1_us_range": [min(durations), max(durations)],
                    "mode1_speedup_range": [min(speeds), max(speeds)],
                }
            )
    return {"optimized_only": optimized_only, "groups": groups, "mode1_ranges": ranges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_twin_kernel(args.csv)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
