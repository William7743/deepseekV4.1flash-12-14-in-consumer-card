"""Inspect verification steps. Keep this parser specific to the pinned 1214 build."""

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

from hybrid import ROOT, intervals, read_groups


def decode_steps(path, steps):
    """Read the last N complete DSpark groups in the caller's recorded trace."""
    lines = [
        line.split()
        for line in path.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    if steps < 1 or len(lines) < 3 * steps:
        raise ValueError("Insufficient trace data")
    tail = lines[-3 * steps :]
    shapes = [int(row[1]) for row in tail]
    if shapes != [382, 4993, 25] * steps:
        raise ValueError(
            "Unexpected graph signature. Identify decode graphs before comparing."
        )

    def parts(row):
        c = Counter()
        for item in row[2:]:
            name, calls, elapsed = item.split(":")
            if int(calls) <= 0 or int(elapsed) < 0:
                raise ValueError("Invalid operation count or duration")
            c[name] += int(elapsed)
        return c

    for i in range(steps):
        draft, target, after = map(parts, tail[3 * i : 3 * (i + 1)])
        total = sum(target.values())
        experts = target["MUL_MAT_ID"]
        dense = sum(target[k] for k in ("queryB", "outB", "outA", "shexp"))
        attention = target["FLASH_ATTN_EXT"]
        yield dict(
            step=i + 1,
            draft_us=sum(draft.values()),
            target_us=total,
            expert_us=experts,
            dense_us=dense,
            attention_us=attention,
            other_target_us=total - experts - dense - attention,
            aux_us=sum(after.values()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace", type=Path, default=ROOT / "measurements/verify-trace.txt"
    )
    parser.add_argument("--steps", type=int, default=13)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    rows = list(decode_steps(args.trace, args.steps))
    if args.export:
        with args.export.open("x", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for field in list(rows[0])[1:]:
        print(
            f"{field[:-3]:15}  {statistics.mean(r[field] for r in rows) / 1000:8.3f} ms/step"
        )
    target = statistics.mean(r["target_us"] for r in rows)
    print(
        f"Conditional rate at three tokens per step with zero other costs: {3e6 / target:.2f} tok/s"
    )
    print(f"Target-step budget at 70 tok/s, three tokens per step: {3000 / 70:.2f} ms")
    if args.trace == ROOT / "measurements/verify-trace.txt" and args.steps == 13:
        ref = read_groups()["staged-xy"][-1]
        if (
            ref["task"],
            ref["accepted"],
            ref["draft_tokens"],
            ref["read_decode_bytes"],
        ) != ("Y", 18, 26, 0):
            raise ValueError("Different archived reference")
        print(f"Client first-to-last duration: {sum(intervals(ref)):.3f} ms")


if __name__ == "__main__":
    main()
