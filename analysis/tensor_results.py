"""Audit the S4000 tensor-kernel runs, per-step timers and Q2_K microchecks."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

from recheck import expected_hashes, load_jsonl, summary, validate

BASE = Path(__file__).resolve().parents[1] / "measurements" / "tensor"
ORDER = (
    "previous-live",
    "previous",
    "gate-pair",
    "projection-chain",
    "projection-chain-local",
    "early-shared",
    "smaller-tile",
    "optimized",
    "full-expert",
    "clean-build",
    "compatbench",
    "pagebase",
    "exbench",
    "wide3",
    "many",
    "rc-short",
    "rc-trace",
    "live-engram",
    "live-repeat",
)
DENSE = ("query_b_us", "output_ab_us", "shared_us", "router_us")
TARGET = ("routed_us", *DENSE, "attention_us", "other_us")


def captures():
    hashes = expected_hashes()
    results = {}
    for name in ORDER:
        data = load_jsonl(BASE / f"{name}.jsonl")
        if len(data) != (
            8 if name in {"live-engram", "live-repeat", "previous-live"} else 10
        ):
            raise ValueError(f"Missing requests for {name}")
        rows = validate(data, name, hashes)
        results[name] = {"all": summary(rows), "last four": summary(rows[-4:])}
        if results[name]["last four"]["read_total_bytes"] != 0:
            raise ValueError(f"The final four are not disk-free for {name}")
    return results


def steps():
    groups = defaultdict(list)
    with (BASE / "steps.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            name = row.pop("profile")
            sample = {key: int(value) for key, value in row.items()}
            if sample["step"] != len(groups[name]) + 1 or min(sample.values()) < 0:
                raise ValueError("Missing or invalid timing")
            groups[name].append(sample)
    output = {}
    for name, rows in groups.items():
        r = load_jsonl(BASE / f"{name}.jsonl")[-1]
        if not (
            len(rows) == 13
            and r["task"] == "Y"
            and r["read_total_bytes"] == 0
            and r["draft_tokens"] == 26
            and r["accepted"] == 18
        ):
            raise ValueError(f"Unexpected verification window for {name}")

        def total_ms(keys):
            return statistics.mean(sum(s[k] for k in keys) for s in rows) / 1000

        output[name] = {
            "routed": total_ms(["routed_us"]),
            "dense_and_router": total_ms(DENSE),
            "attention": total_ms(["attention_us"]),
            "other": total_ms(["other_us"]),
            "target": total_ms(TARGET),
            "draft": total_ms(["draft_us"]),
            "aux": total_ms(["aux_us"]),
        }
    return output


def kernel_records():
    with (BASE / "q2-comparison.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    for row in records:
        if int(row["mismatches"]) or float(row["best_us"]) <= 0:
            raise ValueError("Failed numerical or timing check")
    return records


def main():
    print("profile                   window      ITL ms    P95 ms    tok/s    read GB")
    for name, windows in captures().items():
        for label, r in windows.items():
            print(
                f"{name:24}  {label:9} {1000 * r['median_request_itl_s']:8.2f} "
                f"{1000 * r['pooled_interval_p95_s']:9.2f} {r['median_decode_tokens_per_s']:8.2f} "
                f"{r['read_total_bytes'] / 1e9:10.3f}"
            )
    print("\nLast Y request, mean retained time per verification step in ms")
    print(
        "profile                    routed   dense+router   attention   other   target  draft"
    )
    for name, r in steps().items():
        print(
            f"{name:25} {r['routed']:7.2f} {r['dense_and_router']:14.2f} {r['attention']:11.2f} "
            f"{r['other']:7.2f} {r['target']:8.2f} {r['draft']:6.2f}"
        )
    print(f"\n{len(kernel_records())} Q2_K kernel comparisons with zero mismatches")


if __name__ == "__main__":
    main()
