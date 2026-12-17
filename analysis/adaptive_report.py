"""Recompute all switching phases and verify counts, ordering and signatures."""
import argparse
import csv
import json
from pathlib import Path

from continuation_pairs import MATCH_FIELDS, metrics, validate_row
from hold_memory import summarize_memory
from switch_windows import read_jsonl, references, summarize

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


def timeline(name, phases, base=BASE):
    """Preserve first sightings, immediate returns and repeated requests separately."""
    seen, previous = set(), None
    for phase in phases:
        for r in read_jsonl(base / name / (phase["name"] + ".jsonl")):
            task, index = r["workload"], r["index"]
            if index == 1:
                state = "new" if task not in seen else "repeat" if task == previous else "return"
                seen.add(task)
                previous = task
            times = r["content_ns"]
            yield dict(phase=phase["name"], trial=r["trial"], workload=task, index=index, state=state,
                       cached=r["cached_tokens"], decode_tokens_s=metrics([r])["median_decode_tokens_s"],
                       ttft_s=times[0]/1e9, http_s=r["total_ns"]/1e9,
                       after_text_s=(r["total_ns"]-times[-1])/1e9, decode_mb=r["decode_bytes"]/1e6,
                       restore_s=r["restore_ms"]/1000 if index == 1 else 0.0)


def prior_service(index, cached):
    """Return only the earlier live service's documented, matching warm window."""
    if cached != 132159 or index not in (1, 2):
        raise ValueError("no matched baseline for this cache condition")
    path = BASE.parent / "continuation/live/confirm.jsonl"
    selected = [r for r in read_jsonl(path) if r["index"] == index and r["trial"] in (2, 3, 4)]
    if [r["trial"] for r in selected] != [2, 3, 4]:
        raise ValueError("incomplete baseline")
    ref = references()["L", index]
    for r in selected:
        validate_row(r)
        if any(r[k] != ref[k] for k in MATCH_FIELDS):
            raise ValueError("mismatched baseline")
    return metrics(selected)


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
        if workload == "L" and cached == 132159:
            old = prior_service(index, cached)
            result[-1]["prior_service"] = old
            result[-1]["decode_change_percent"] = (
                result[-1]["median_decode_tokens_s"] / old["median_decode_tokens_s"] - 1) * 100
            for k in ("median_ttft_s", "median_ttot_s", "p95_gap_ms"):
                result[-1][k + "_change"] = result[-1][k] - old[k]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--run", action="append", help="filter after verifying the complete archive")
    select.add_argument("--pair", nargs=2, metavar=("CODE_FIRST", "LONG_FIRST"),
                        help="pool the two alternating phases of one build as JSON")
    select.add_argument("--timeline", help="show every request and first appearance of a task")
    parser.add_argument("--all", action="store_true", help="also print cold starts and learning")
    args = parser.parse_args()
    runs = all_runs()
    if args.timeline:
        if args.timeline not in runs:
            parser.error("unknown run name")
        series = list(timeline(args.timeline, runs[args.timeline]))
        if args.json:
            print(json.dumps(series, indent=2, allow_nan=False))
            return
        print("phase trial reply state cache tok/s TTFT_s HTTP_s tail_s decode_MB restore_s")
        for r in series:
            print(r["phase"], r["trial"], r["workload"] + str(r["index"]), r["state"], r["cached"],
                  *(f"{r[k]:.3f}" for k in ("decode_tokens_s", "ttft_s", "http_s", "after_text_s",
                                             "decode_mb", "restore_s")))
        return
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
