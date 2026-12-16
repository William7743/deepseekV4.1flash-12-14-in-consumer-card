"""Recompute the S4000 decode experiments using the recorded SSE timestamps."""
import csv
import json
import math
import statistics as stats
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "measurements"


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def verify(rows, refs):
    if not rows:
        raise ValueError("empty series")
    for i, row in enumerate(rows):
        task = row["task"]
        short = task in {"X", "Y"}
        if short and task != "XY"[i % 2]:
            raise ValueError("unexpected prompt order")
        stamp = row["timestamps_relative_s"]
        ref = refs[task]
        if any(row[k] != ref[k] for k in ("output_sha256", "completion_tokens", "prompt_tokens")):
            raise ValueError(f"changed lengths or output at row {i}")
        if row["cached_tokens"] or len(stamp) != row["completion_tokens"]:
            raise ValueError("cached prompt or incomplete stream")
        if not all(math.isfinite(t) and t > 0 for t in stamp) or stamp != sorted(stamp) or stamp[-1] <= stamp[0]:
            raise ValueError("invalid event times")
        if not 0 <= row["accepted"] <= row["draft_tokens"]:
            raise ValueError("invalid draft counters")
        reads = [row["read_total_bytes"]] if short else [row["read_prefill_bytes"], row["read_decode_bytes"]]
        if min(reads) < 0:
            raise ValueError("invalid read counters")


def summarize(rows):
    times = [r["timestamps_relative_s"] for r in rows]
    gaps = sorted(1000 * (b - a) for t in times for a, b in zip(t, t[1:]))
    ms = [(t[-1] - t[0]) * 1000 / (len(t) - 1) for t in times]
    return dict(n=len(rows), ttft_s=stats.median(t[0] for t in times),
                tpot_ms=stats.median(ms), tps=stats.median(1000 / x for x in ms),
                p95_gap_ms=gaps[math.ceil(.95 * len(gaps)) - 1],
                read_gb=sum(r.get("read_total_bytes", 0) + r.get("read_prefill_bytes", 0)
                            + r.get("read_decode_bytes", 0) for r in rows) / 1e9)


def main():
    refs = {r["task"]: r for f in ["live-repeat.jsonl", "eg-long.jsonl"] for r in load(DATA / "tensor" / f)}
    directory = DATA / "decode"
    for file in sorted(directory.glob("*.jsonl")):
        rows = load(file)
        verify(rows, refs)
        size = 4 if file.stem.endswith("-short") else 2
        for name, section in (("all", rows), ("last", rows[-size:])):
            print(file.stem, name, " ".join(f"{k}={v:.3f}" for k, v in summarize(section).items()))
    with (directory / "residency.csv").open() as f:
        records = list(csv.DictReader(f))
    for step in (945, 512, 256, 128):
        selected = [r for r in records if int(r["pages_per_hint"]) == step]
        print(step, "pages per hint", len(selected), "regions",
              stats.mean(int(r["ready_after_5ms"]) for r in selected), "mean resident pages")
    with (directory / "affinity.csv").open() as f:
        for r in csv.DictReader(f):
            if r["output_sha256"] != refs["intervals"]["output_sha256"] or int(r["read_decode_bytes"]) != 0:
                raise ValueError("affinity control failed")
            print(r["placement"], round(int(r["tokens_after_first"]) * 1000 / float(r["decode_ms"]), 2), "tok/s")


if __name__ == "__main__":
    main()
