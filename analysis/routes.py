"""Weighted coverage of the recorded target-model expert selections."""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_BYTES = 3 * 3_870_720
REPACKED_BYTES = 3 * 4_423_680


def frequencies(data):
    """Count a layer-expert once per forward, including repeat forwards."""
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty array of forwards")
    counts = Counter()
    for forward in data:
        if not isinstance(forward, list) or len(forward) != 40:
            raise ValueError("Each forward must contain 40 layers")
        if not isinstance(forward[0], list) or len(forward[0]) not in (6, 18):
            raise ValueError("Expected one or three positions per forward")
        width = len(forward[0])
        for layer, row in enumerate(forward):
            if not isinstance(row, list) or len(row) != width:
                raise ValueError("Inconsistent position count across layers")
            if any(type(x) is not int or not 0 <= x < 384 for x in row):
                raise ValueError("Expected integer expert IDs in [0, 384)")
            if any(len(set(row[i : i + 6])) != 6 for i in range(0, width, 6)):
                raise ValueError(
                    "A single position cannot select the same expert twice"
                )
            counts.update((layer, expert) for expert in set(row))
    return counts


def load(label):
    data = json.loads(
        (ROOT / "measurements" / "route" / f"{label}.json").read_text(encoding="utf8")
    )
    return data, frequencies(data)


def plan(counts):
    """Keep frequent entries first. Use layer then ID to break ties."""
    return sorted(counts, key=lambda key: (-counts[key], key))


def coverage(selected, target):
    """Compute the share of the target's layer-expert uses in a fixed set."""
    selected = set(selected)
    return sum(n for k, n in target.items() if k in selected), sum(target.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=["X", "Y"], help="Write only layer and ID")
    parser.add_argument("--limit", type=int, help="Maximum number of layer-experts")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.plan:
        for layer, expert in plan(load(args.plan)[1])[: args.limit]:
            print(layer, expert)
        return
    samples = {name: load(name) for name in "XY"}
    for name, (frames, counts) in samples.items():
        selected = plan(counts)[: args.limit]
        print(
            f"{name}  {len(frames)} forwards  {sum(counts.values())} uses  "
            f"{len(selected)}/{len(counts)} selected layer-experts  "
            f"{len(selected) * RAW_BYTES / 2**30:.2f} GiB raw  "
            f"{len(selected) * REPACKED_BYTES / 2**30:.2f} GiB repacked"
        )
        for other, (_, target) in samples.items():
            numerator, total = coverage(selected, target)
            print(f"  {name} -> {other}  {numerator}/{total}  {numerator / total:.2%}")


if __name__ == "__main__":
    main()
