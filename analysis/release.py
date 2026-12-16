"""Check the published S4000 deployment verification and recompute its metrics."""

import hashlib
import json

from hybrid import ROOT, read_groups, read_jsonl, summarize


def validate():
    checks = json.loads(
        (ROOT / "measurements/release-checks.json").read_text(encoding="utf8")
    )
    actual = {r["task"]: r["answer"] for r in checks["held_out"]}
    if actual != {"arithmetic": "95", "code": "ASUM", "json": "[3,6,9]"}:
        raise ValueError("Unexpected holdout answers")
    for r in checks["held_out"]:
        if not (
            r["head_sha256"]
            == r["hybrid_sha256"]
            == hashlib.sha256(r["answer"].encode()).hexdigest()
        ):
            raise ValueError("Held-out answer hash mismatch")
    kv = checks["kv_probe"]
    if not (
        kv["saved"] == kv["restored"] == kv["reused"] == 22
        and kv["same_first_token"]
        and kv["bytes"] > 0
    ):
        raise ValueError("KV check failed")
    refs = {r["task"]: r["output_sha256"] for r in read_groups()["rebuild-xy"]}
    rows = read_jsonl("measurements/release-streaming.jsonl")
    if [r["task"] for r in rows] != list("XYXYXYXY"):
        raise ValueError("Unexpected question sequence")
    for idx, row in enumerate(rows):
        if row["idx"] != idx + 1 or row["output_sha256"] != refs[row["task"]]:
            raise ValueError("Changed output or request index")
    return rows


def main():
    samples = validate()
    print("Three holdouts, eight streaming answers and one KV restoration verified")
    for n in (8, 4):
        subset = samples[-n:]
        itl, p95, rate = summarize(subset)
        reads = sum(r["read_total_bytes"] for r in subset) / 1e9
        print(
            f"last {n}   ITL {itl:.2f} ms   gap P95 {p95:.2f} ms   {rate:.2f} tok/s   read {reads:.3f} GB"
        )


if __name__ == "__main__":
    main()
