"""Recompute all switching phases and verify counts, ordering and signatures."""
import argparse
import csv
import json
from pathlib import Path

from continuation_pairs import metrics
from hold_memory import summarize_memory
from switch_windows import read_jsonl, summarize

BASE = Path(__file__).resolve().parents[1] / "measurements" / "adaptive"
FAULTS = ["prefill_minor", "prefill_major", "decode_minor", "decode_major"]


def check_faults(path, rows):
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["trial", "workload", "index", *FAULTS]:
            raise ValueError(f"{path}: invalid fault header")
        records = list(reader)
    if len(records) != len(rows):
        raise ValueError(f"{path}: fault counts do not cover every request")
    for item, row in zip(records, rows):
        if (any(item[k] != str(row[k]) for k in ("trial", "workload", "index"))
                or None in item or any(not (item[k] or "").isdecimal() for k in FAULTS)):
            raise ValueError(f"{path}: inconsistent fault counter")


def read_run(directory, definition):
    """Require a complete ordered sequence, including failed speed targets."""
    before = None
    last_epoch = None
    results = []
    names = {p.stem for p in directory.glob("*.jsonl")}
    plan = definition["phases"]
    expected = {name for name, _ in plan}
    if not names or names != expected or len(plan) != len(names):
        raise ValueError(f"{directory.name}: missing, extra or repeated measurement phases")
    if definition.get("memory") or (directory / "activity.csv").exists():
        summarize_memory(directory / "activity.csv")
    for name, order in plan:
        path = directory / f"{name}.jsonl"
        rows = list(read_jsonl(path))
        stats = summarize(rows, before=before)
        schedule = "".join(r["workload"] for r in rows if r["index"] == 1)
        if schedule != order:
            raise ValueError(f"{path}: expected {order}, found {schedule}")
        if last_epoch is not None and rows[0]["epoch"] <= last_epoch:
            raise ValueError(f"{path}: overlapping trial labels")
        last_epoch = rows[-1]["epoch"]
        before = schedule[-1]
        if definition.get("faults"):
            check_faults(path.with_suffix(".faults.csv"), rows)
        results.append(dict(name=name, order=order, build=definition.get("build", directory.name),
                            responses=len(rows), **stats))
    return results


def all_runs(base=BASE):
    runs = json.loads((base / "runs.json").read_text(encoding="utf8"))
    if {p.parent.name for p in base.glob("*/*.jsonl")} != set(runs):
        raise ValueError("measurement directories disagree with runs.json")
    return {name: read_run(base / name, spec) for name, spec in runs.items()}


def both_orders(reports, names, base=BASE):
    """Pool only complete alternations from one code-first and one long-first start."""
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("provide two different runs")
    requests = {}
    found = set()
    builds = set()
    for name in names:
        phases = [p for p in reports[name] if p["name"] in ("cross", "swap")]
        if len(phases) != 1:
            raise ValueError("expected exactly one cross or swap phase")
        phase = phases[0]
        builds.add(phase["build"])
        found.add(phase["name"])
        if any(t["kind"] != "switch" for t in phase["trials"]):
            raise ValueError("only uninterrupted alternations can be pooled")
        for r in read_jsonl(base / name / (phase["name"] + ".jsonl")):
            key = r["workload"], r["index"], r["cached_tokens"]
            requests.setdefault(key, []).append(r)
    if found != {"cross", "swap"}:
        raise ValueError("compare opposite startup orders")
    if len(builds) != 1:
        raise ValueError("compare the same configuration in both orders")
    result = []
    for (workload, index, cached), rows in sorted(requests.items()):
        rates = [metrics([r])["median_decode_tokens_s"] for r in rows]
        result.append(dict(workload=workload, index=index, cached_tokens=cached, **metrics(rows),
                           min_decode_tokens_s=min(rates), max_decode_tokens_s=max(rates),
                           count_at_least_21=sum(v >= 21 for v in rates),
                           decode_bytes=sum(r["decode_bytes"] for r in rows)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--run", action="append", help="filter after verifying the complete archive")
    select.add_argument("--pair", nargs=2, metavar=("CODE_FIRST", "LONG_FIRST"),
                        help="pool the two alternating phases of one build as JSON")
    parser.add_argument("--all", action="store_true", help="also print cold starts and learning")
    args = parser.parse_args()
    runs = all_runs()
    if args.pair:
        if set(args.pair) - set(runs):
            parser.error("unknown run name")
        print(json.dumps(both_orders(runs, args.pair), indent=2, allow_nan=False))
        return
    if args.run:
        if set(args.run) - set(runs):
            parser.error("unknown run name")
        runs = {k: runs[k] for k in args.run}
    if args.json:
        print(json.dumps(runs, indent=2, allow_nan=False))
        return
    print("run  phase  request  type  cache  n  >=21  median_tps  min_tps  ttft_s  p95_gap_ms  total_s  decode_MB")
    for run, phases in runs.items():
        for p in phases:
            if not args.all and p["name"] in ("warm", "work", "learn", "begin"):
                continue
            for r in p["requests"]:
                print(run, p["name"], r["workload"] + str(r["index"]), r["kind"], r["cached_tokens"],
                      r["requests"], r["count_at_least_21"] if r["workload"] != "L" else "-",
                      f"{r['median_decode_tokens_s']:.3f}", f"{r['min_decode_tokens_s']:.3f}",
                      f"{r['median_ttft_s']:.3f}", f"{r['p95_gap_ms']:.2f}",
                      f"{r['median_ttot_s']:.3f}", f"{r['decode_bytes']/1e6:.3f}")


if __name__ == "__main__":
    main()
