"""Offline validation and paired summary for bench.py JSONL captures."""

import argparse
import json
import math
import statistics

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ValidationError(ValueError):
    """A capture does not meet the benchmark invariants."""


def load_jsonl(path):
    rows = []
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValidationError(
                        f"{path}:{line_number}: invalid JSON"
                    ) from error
                if not isinstance(row, dict):
                    raise ValidationError(
                        f"{path}:{line_number}: row must be an object"
                    )
                rows.append(row)
    except OSError as error:
        raise ValidationError(f"cannot read {path}: {error}") from error
    if not rows:
        raise ValidationError(f"{path}: no rows")
    return rows


def expected_hashes():
    rows = load_jsonl(ROOT / "measurements" / "clean-build.jsonl")
    result = {}
    for row in rows:
        task = row.get("task")
        digest = row.get("output_sha256")
        if task not in {"X", "Y"} or not isinstance(digest, str):
            raise ValidationError("clean-build.jsonl has invalid task/hash")
        result[task] = digest
    if set(result) != {"X", "Y"}:
        raise ValidationError("clean-build.jsonl must contain X and Y hashes")
    return result


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate(rows, label, hashes):
    if len(rows) < 4 or len(rows) % 2:
        raise ValidationError(f"{label}: row count must be even and at least 4")
    normalized = []
    for position, row in enumerate(rows, 1):
        task = "X" if position % 2 else "Y"
        if row.get("task") != task:
            raise ValidationError(f"{label}: row {position} must be task {task}")
        if row.get("idx") != position:
            raise ValidationError(f"{label}: idx must increase from 1 (row {position})")
        for key, expected in (
            ("prompt_tokens", 34),
            ("completion_tokens", 32),
            ("cached_tokens", 0),
        ):
            if row.get(key) != expected or isinstance(row.get(key), bool):
                raise ValidationError(
                    f"{label}: row {position} requires {key}={expected}"
                )
        stamps = row.get("timestamps_relative_s")
        if (
            not isinstance(stamps, list)
            or len(stamps) != 32
            or not all(finite_number(v) and v > 0 for v in stamps)
        ):
            raise ValidationError(
                f"{label}: row {position} needs 32 finite positive timestamps"
            )
        if any(b < a for a, b in zip(stamps, stamps[1:])):
            raise ValidationError(
                f"{label}: row {position} timestamps must be nondecreasing"
            )
        if row.get("output_sha256") != hashes[task]:
            raise ValidationError(
                f"{label}: row {position} hash differs from clean-build {task}"
            )
        disk = row.get("read_total_bytes")
        if disk is not None and (
            not isinstance(disk, int) or isinstance(disk, bool) or disk < 0
        ):
            raise ValidationError(
                f"{label}: row {position} read_total_bytes must be a nonnegative integer or null"
            )
        duration = stamps[-1] - stamps[0]
        if duration <= 0:
            raise ValidationError(f"{label}: row {position} has zero elapsed time")
        normalized.append(
            {
                "idx": position,
                "task": task,
                "itl_s": duration / 31,
                "decode_tokens_per_s": 31 / duration,
                "read_total_bytes": disk,
                "gaps_s": [b - a for a, b in zip(stamps, stamps[1:])],
            }
        )
    return normalized


def summary(rows):
    gaps = sorted(gap for row in rows for gap in row["gaps_s"])
    p95 = gaps[math.ceil(0.95 * len(gaps)) - 1]
    return {
        "requests": len(rows),
        "median_request_itl_s": statistics.median(row["itl_s"] for row in rows),
        "median_decode_tokens_per_s": statistics.median(
            row["decode_tokens_per_s"] for row in rows
        ),
        "pooled_interval_p95_s": p95,
        "read_total_bytes": sum(row["read_total_bytes"] for row in rows)
        if all(row["read_total_bytes"] is not None for row in rows)
        else None,
        "by_task": {
            task: {
                "median_request_itl_s": statistics.median(
                    r["itl_s"] for r in rows if r["task"] == task
                ),
                "median_decode_tokens_per_s": statistics.median(
                    r["decode_tokens_per_s"] for r in rows if r["task"] == task
                ),
            }
            for task in ("X", "Y")
        },
    }


def compare(control, candidate):
    hashes = expected_hashes()
    base = validate(load_jsonl(control), "control", hashes)
    test = validate(load_jsonl(candidate), "candidate", hashes)
    if len(base) != len(test):
        raise ValidationError(
            "control and candidate must have the same number of paired rows"
        )
    groups = [("all", base, test)]
    if len(base) > 4:
        groups.append(("last_four", base[-4:], test[-4:]))
    result = {"control": str(control), "candidate": str(candidate), "groups": {}}
    for name, b_rows, c_rows in groups:
        b_sum, c_sum = summary(b_rows), summary(c_rows)
        paired = []
        for b, c in zip(b_rows, c_rows):
            if b["task"] != c["task"]:
                raise ValidationError("control and candidate task sequences differ")
            paired.append(
                {
                    "idx": b["idx"],
                    "task": b["task"],
                    "itl_change_percent": (c["itl_s"] / b["itl_s"] - 1) * 100,
                }
            )
        per_task = {}
        for task in ("X", "Y"):
            changes = [p["itl_change_percent"] for p in paired if p["task"] == task]
            per_task[task] = statistics.median(changes)
        result["groups"][name] = {
            "control": b_sum,
            "candidate": c_sum,
            "paired_itl_change_percent": statistics.median(
                p["itl_change_percent"] for p in paired
            ),
            "paired_itl_change_percent_by_task": per_task,
            "paired": paired,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        print(
            json.dumps(compare(args.control, args.candidate), indent=2, allow_nan=False)
        )
    except ValidationError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
