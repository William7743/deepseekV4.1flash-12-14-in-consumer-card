"""Recompute the DSpark draft-cap sweep with the same selection for each cap."""

from collections import defaultdict

from hybrid import read_jsonl, summarize


def datasets(confidence=False):
    refs = {
        r["task"]: r["output_sha256"]
        for r in read_jsonl("measurements/clean-build.jsonl")
    }
    groups = defaultdict(list)
    file = (
        "measurements/widths-confidence-060.jsonl"
        if confidence
        else "measurements/widths.jsonl"
    )
    for row in read_jsonl(file):
        width = row["width"]
        idx = len(groups[width])
        if (
            row["task"] != "XY"[idx % 2]
            or row["index"] != idx + 1
            or row["round"] != idx // 2 + 1
        ):
            raise ValueError("Missing or reordered observations")
        if row["output_sha256"] != refs[row["task"]]:
            raise ValueError("Output mismatch")
        if not (
            0 <= row["accepted"] <= row["draft_tokens"] and row["read_total_bytes"] >= 0
        ):
            raise ValueError("Invalid counters")
        groups[width].append(row)
    if sorted(groups) != ([2, 5] if confidence else [2, 3, 4, 5]) or any(
        len(v) != 8 for v in groups.values()
    ):
        raise ValueError("Incomplete draft sweep")
    return groups


def describe(threshold, groups):
    print(f"Confidence threshold {threshold:.2f}")
    print("cap  subset   ITL ms   p95 ms   tok/s  accepted/proposed  storage GB")
    for n, group in sorted(groups.items()):
        for count in (8, 4, 2):
            data = group[-count:]
            accepted = sum(x["accepted"] for x in data)
            proposed = sum(x["draft_tokens"] for x in data)
            reads = sum(x["read_total_bytes"] for x in data)
            itl, tail, speed = summarize(data)
            print(
                f"{n:3}  last {count}  {itl:7.2f}  {tail:7.2f}  {speed:6.2f}"
                f"  {accepted:8}/{proposed:<8}   {reads / 1e9:9.3f}"
            )


if __name__ == "__main__":
    describe(0.0, datasets())
    describe(0.6, datasets(confidence=True))
