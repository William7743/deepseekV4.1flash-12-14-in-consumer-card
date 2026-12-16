"""Recompute single-session KV placement results, including the independent control."""

from pathlib import Path
import argparse
import csv
import math
import re
import statistics as stats
from collections import defaultdict

from kv_pairs import read_jsonl, summarize, validate_row

BASE = Path(__file__).resolve().parents[1] / "measurements" / "kv"
SLOT_BYTES = 3 * 3870720
PAGE = 64 * 1024
MAX_SLOTS = 3450
LEVELS = (128, 512, 2048, 4096, 8192)
CODES = {"host": 0, "dynamic": 1, "spare": 2, "check": 3}
IDENTITY = (
    "input_sha256",
    "output_sha256",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
)
PAIR_KEYS = IDENTITY + ("draft_tokens", "accepted")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def gpu_heads(row):
    if row["mode"] == "host":
        return 0
    return row.get("heads", 64)


def validate(row):
    """Validate an individual receipt before comparing configurations."""
    m = row["mode"]
    need(
        m in CODES and type(row["pair"]) is int and row["pair"] >= 0,
        "Invalid mode or pair",
    )
    validate_row(
        dict(row, mode="host" if m == "host" else "dynamic", pair=max(1, row["pair"]))
    )
    n = row["prompt_tokens"]
    need(
        n == row["level"] and n in LEVELS and row["cached_tokens"] == n - 8,
        "Invalid cached prefix",
    )
    need(
        len(row["timestamps_relative_s"]) == row["completion_tokens"] == 32,
        "Expected 32 output events",
    )
    need(not row["pair"] or m != "check", "A shadow execution is not a timed trial")
    need(
        type(row["read_prompt_bytes"]) is int and row["read_prompt_bytes"] >= 0,
        "Prompt read counter",
    )
    if row["build"] == "plain":
        need(m == "host" and row.get("trigger") is None, "Unexpected experimental path")
        return
    cfg = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", row.get("trigger") or "")}
    need(
        cfg.get("epoch") == row["epoch"] and cfg.get("mode") == CODES[m],
        "Wrong driver mode",
    )
    if m == "host":
        need(
            cfg["expert_max"] == MAX_SLOTS and not row.get("counters"),
            "Expert ceiling did not return",
        )
        return
    t = row["telemetry"]
    need(
        t["epoch"] == row["epoch"] and t["mode"] == CODES[m] and t["refused"] == 0,
        "Skipped layer or mismatched counters",
    )
    need(row.get("end_marker") in {"switch", "end"}, "Incomplete profile")
    need(
        all(type(v) is int and v >= 0 for v in t.values()),
        "Negative or invalid counter",
    )
    h = gpu_heads(row)
    need(h in (16, 32, 48, 64) and cfg.get("q_heads", 64) == h, "Unexpected head split")
    need(
        t["calls"] > 0 and t["calls"] % 40 == 0 and t["heads"] == t["calls"] * h * 3,
        "Unexpected score shape",
    )
    need(
        0 < t["unique_rows"] <= t["pages"] * 64 and t["high"] > 0,
        "Impossible cache occupancy",
    )
    need(
        t["off"] == t["peak"] == math.ceil(t["pages"] * PAGE / SLOT_BYTES),
        "GPU pool accounting",
    )
    expected = MAX_SLOTS if m == "spare" else MAX_SLOTS - t["off"]
    need(
        t["live"] <= t["cap"] == expected and t["evict"] <= MAX_SLOTS - t["cap"],
        "Invalid ownership of an expert slot",
    )


def metric(row):
    ts = row["timestamps_relative_s"]
    return 1000 * (ts[-1] - ts[0]) / (len(ts) - 1)


def key(row):
    return (row["level"], row["pair"], row["mode"], gpu_heads(row))


def load(base, name):
    records = list(read_jsonl(base / (name + ".jsonl")))
    need(records, "Empty set")
    epoch = set()
    for row in records:
        need(
            row["build"] == name and row["epoch"] not in epoch,
            "Wrong dataset label or duplicate epoch",
        )
        epoch.add(row["epoch"])
        validate(row)
    need(len({key(r) for r in records}) == len(records), "Duplicate observation")
    return records


def compare(rows, mode="dynamic", heads=48):
    """Pair a policy with CPU attention in its own process at each level."""
    need(mode in ("dynamic", "spare"), "Unknown comparison")
    selected = []
    for r in rows:
        if r["pair"] == 0:
            continue
        if r["mode"] == "host":
            selected.append(r)
        if r["mode"] == mode and gpu_heads(r) == heads:
            selected.append(dict(r, mode="dynamic"))
    need(selected, "No matching pair records")
    return summarize(selected)


def summarize_rows(rows):
    times = [metric(v) for v in rows]
    gaps = sorted(
        1000 * (t - s)
        for v in rows
        for s, t in zip(v["timestamps_relative_s"], v["timestamps_relative_s"][1:])
    )
    tel = [r["telemetry"] for r in rows if r["mode"] != "host"]
    return dict(
        n=len(rows),
        median_itl_ms=stats.median(times),
        median_tokens_s=stats.median(1000 / v for v in times),
        pooled_p95_ms=gaps[math.ceil(0.95 * len(gaps)) - 1],
        median_ttft_ms=1000 * stats.median(r["timestamps_relative_s"][0] for r in rows),
        decode_bytes=sum(r["read_decode_bytes"] for r in rows),
        reserved_slots=max((z["off"] for z in tel), default=0),
        max_evictions=max((z["evict"] for z in tel), default=0),
        median_upload_MB=stats.median(z["upload"] * 1024 / 1e6 for z in tel)
        if tel
        else 0,
    )


def by_cell(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["pair"]:
            groups[(r["level"], r["mode"], gpu_heads(r))].append(r)
    return {k: summarize_rows(v) for k, v in sorted(groups.items())}


def check_identities(runs):
    groups = defaultdict(set)
    for records in runs.values():
        for row in records:
            groups[row["level"]].add(tuple(row[k] for k in IDENTITY))
    for level, ids in groups.items():
        need(len(ids) == 1, f"Different payloads or outputs at {level}")
    return {k: len(v) for k, v in groups.items()}


def check_scores(path):
    cases = set()
    for s in path.read_text().splitlines():
        match = re.fullmatch(
            r"N(\d+) order(\d+) mismatch=0/(\d+) rel=0 best=([0-9.]+)us", s
        )
        need(match is not None, "Numerical mismatch or invalid score log")
        n, h, cnt = map(int, match.groups()[:3])
        need(
            cnt == 192 * n and float(match[4]) > 0 and (n, h) not in cases,
            "Invalid score check",
        )
        cases.add((n, h))
    need(
        cases
        == {(n, h) for n in (128, 256, 512, 1024, 2048, 4096) for h in (1, 2, 4, 8)},
        "Missing numerical case",
    )
    return sum(192 * n for n, h in cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["by-position", "half", "grid", "long8", "growth", "confirm", "plain"],
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    runs = {k: load(args.base, k) for k in args.runs}
    print("Unique input and answer pairs by level", check_identities(runs))
    print(
        "Verified score comparisons including all tilings",
        check_scores(args.base / "scores.txt"),
    )
    ledger = []
    for label, records in runs.items():
        print(f"{label} ({len(records)} records including checks)")
        cells = by_cell(records)
        for (lev, mode, h), v in cells.items():
            print(
                f"  {lev:5} {mode:8} {h:2} heads n={v['n']} ITL={v['median_itl_ms']:.2f} ms  P95={v['pooled_p95_ms']:.2f} ms  {v['median_tokens_s']:.2f} tok/s  {v['decode_bytes'] / 1e6:.3f} MB disk  {v['reserved_slots']} slots  {v['median_upload_MB']:.2f} MB KV writes"
            )
            ledger.append(dict(build=label, level=lev, mode=mode, gpu_heads=h, **v))
        if label not in ("growth", "plain"):
            for m, h in sorted({(m, h) for lev, m, h in cells if m != "host"}):
                pairs = compare(records, m, h)["pairs"]
                print(
                    "  ",
                    m,
                    h,
                    "matched",
                    sum(p["matched"] for p in pairs),
                    "/",
                    len(pairs),
                    "without decode reads",
                    sum(p["zero_read"] and p["matched"] for p in pairs),
                )
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(ledger[0]), lineterminator="\n")
            output.writeheader()
            output.writerows(ledger)


if __name__ == "__main__":
    main()
