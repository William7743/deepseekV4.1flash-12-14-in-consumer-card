"""Recompute paired first-exposure numbers from public, relative-time receipts."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics as stats
import sys

from continuation_pairs import MATCH_FIELDS, metrics, read_jsonl, validate_row
from first_use import CODE_FIELDS, summarize, validate_phase
from switch_windows import references, ram_references

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements" / "first-use"
sys.path.insert(0, str(ROOT / "scripts"))
from compare_agentx import digest  # noqa: E402
from first_cases import payload  # noqa: E402

ORDER = "h01 h05 h09 h02 h06 h10 h03 h07 h11 h04 h08 h12".split()
DEV = ["d01", "d05", "d09"]
CASE_SHA = "b9fe1f4e7237bf052da8b369ff2f9df1c3d20e14bd5a413c0d39cd8b16beac03"


def verify_source():
    data = (ROOT / "scripts/first_cases.py").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != CASE_SHA:
        raise ValueError("case definitions have changed")


def validate_payload(row):
    validate_row(row)
    key = row["workload"]
    if key == "L":
        i = row["index"]
        ref = (
            references()["L", i]
            if row["cached_tokens"] == 132159
            else ram_references()[i]
        )
        if any(row[f] != ref[f] for f in MATCH_FIELDS):
            raise ValueError(
                "long request, cache state or answer differs from reference"
            )
    elif key == "C":
        if any(row[f] != references()["C", 1][f] for f in CODE_FIELDS):
            raise ValueError("familiar code case changed")
    elif digest(payload(key)) != row["payload_sha256"] or row["cached_tokens"]:
        raise ValueError("invalid request digest or nonzero cached prompt")


def load_period(directory, order):
    primer = list(read_jsonl(directory / "learn.jsonl"))
    phase = list(read_jsonl(directory / "exposure.jsonl"))
    if [(r["trial"], r["workload"], r["index"]) for r in primer] != [
        (i, "L", j) for i in range(3) for j in (1, 2)
    ]:
        raise ValueError("expected three complete long-only primer pairs")
    if (
        len({r["mode"] for r in primer + phase}) != 1
        or primer[-1]["epoch"] >= phase[0]["epoch"]
    ):
        raise ValueError("inconsistent run label or clock order")
    for r in primer + phase:
        validate_payload(r)
    validate_phase(phase, order)
    return primer, phase


def block_stats(rows):
    if not rows:
        raise ValueError("empty group")
    result = metrics(rows)
    rates = [metrics([r])["median_decode_tokens_s"] for r in rows]
    result.update(
        min_rate=min(rates),
        max_rate=max(rates),
        count_ge31=sum(x >= 31 for x in rates),
        total_seconds=sum(r["total_ns"] for r in rows) / 1e9,
        median_tail_s=stats.median(
            (r["total_ns"] - r["content_ns"][-1]) / 1e9 for r in rows
        ),
        median_post_first_read_gb=stats.median(r["decode_bytes"] / 1e9 for r in rows),
        pooled_tokens_s=1e9
        * sum(r["completion_tokens"] - 1 for r in rows)
        / sum(r["content_ns"][-1] - r["content_ns"][0] for r in rows),
    )
    return result


def by_arm(periods):
    primer = []
    first = []
    combined = []
    for directory, order in periods:
        warm, rows = load_period(directory, order)
        primer.extend(warm)
        first.append(rows[0])
        # Renumber only this in-memory view. Keep both original files untouched.
        trial_base = 0 if not combined else combined[-1]["trial"] + 1
        epoch_base = 0 if not combined else combined[-1]["epoch"] + 1
        combined.extend(
            dict(z, trial=z["trial"] + trial_base, epoch=z["epoch"] + epoch_base)
            for z in rows
        )
    code = [r for r in combined if r["workload"] != "L"]
    long = [r for r in combined if r["workload"] == "L"]
    groups = defaultdict(list)
    for r in long:
        groups[f"L{r['index']}_cached_{r['cached_tokens']}"].append(r)
    return dict(
        cold_after_primer=[
            dict(workload=r["workload"], **block_stats([r])) for r in first
        ],
        coding=block_stats(code),
        long_all=block_stats(long),
        long_by_reuse={k: block_stats(g) for k, g in sorted(groups.items())},
        primer=block_stats(primer),
        restores_s=sum(r["restore_ms"] for r in long if r["index"] == 1) / 1000,
        median_long_pair_including_restore_s=stats.median(
            r["through_body_ns"] / 1e9 for r in long if r["index"] == 2
        ),
    ), combined


def pair_summary(left, right, order, final=False):
    a, x = by_arm(left)
    b, y = by_arm(right)
    result = summarize(x, y, order, require_heldout=final)
    common = {"control": a, "candidate": b}
    # Validate the complete order separately from hash and clock comparisons.
    for w in common.values():
        if w["coding"]["requests"] != len(order):
            raise ValueError("incomplete case count")
    return {
        "arms": common,
        "comparable": result["comparable"],
        "diagnostics": result["diagnostics"],
        "wins": result["coding_candidate_wins"],
        "identical_decode_counters": sum(
            r["draft_tokens"] == s["draft_tokens"] and r["accepted"] == s["accepted"]
            for r, s in zip(x, y)
            if r["workload"] != "L"
        ),
        "cases": [
            {
                "id": z["workload"],
                "control": z["control"],
                "candidate": z["candidate"],
                "differences": z["differences"],
            }
            for z in result["coding"]
        ],
        "passed_rate": result["comparable"] and b["coding"]["count_ge31"] == len(order),
    }


def validate_lock(base):
    def blob(p):
        return p.read_bytes().replace(b"\r\n", b"\n")

    lock = blob(base / "lock.json")
    plan = blob(base / "plan.json")
    if (
        sha256(lock).hexdigest()
        != "a501a8122ec942d9e8428ef3b35599b4b5db13d47edd24cd6b97f03f67cb8213"
    ):
        raise ValueError("server lock changed")
    meta = json.loads(lock)
    trial = json.loads(plan)
    if (
        sha256(plan).hexdigest() != meta["plan_sha256"]
        or trial["source_sha256"] != CASE_SHA
        or trial["prior_sha256"]
        != sha256(blob(DATA / "micro" / "prior.csv")).hexdigest()
    ):
        raise ValueError("experiment identity mismatch")
    raw = (
        json.dumps(
            {k: [payload(k)] for k in ORDER}, ensure_ascii=False, separators=(",", ":")
        )
        + "\n"
    )
    if sha256(raw.encode()).hexdigest() != trial["payload_file_sha256"]:
        raise ValueError("request serialization changed")
    periods = trial["sessions"]
    if [p["period"] for p in periods] != [
        "a-control",
        "a-candidate",
        "b-candidate",
        "b-control",
    ]:
        raise ValueError("expected counterbalanced period order")
    for i, p in enumerate(periods):
        order = ORDER[:6] if i < 2 else ORDER[6:]
        if p["sequence"] != [
            {"phase": "learn", "requests": ["L"] * 3},
            {
                "phase": "exposure",
                "requests": [key for task in order for key in (task, "L")],
            },
        ]:
            raise ValueError("run schedule changed")
        if p["server"] != ("rbase" if i in (0, 3) else "blended"):
            raise ValueError("wrong server mapping")
    return periods


def heldout():
    verify_source()
    base = DATA / "heldout"
    for phase in validate_lock(base):
        for name in ("learn", "exposure"):
            receipts = read_jsonl(base / phase["period"] / (name + ".jsonl"))
            if any(row["mode"] != phase["id"] for row in receipts):
                raise ValueError("wrong process label")

    def directories(label):
        return [(base / f"a-{label}", ORDER[:6]), (base / f"b-{label}", ORDER[6:])]

    return pair_summary(directories("control"), directories("candidate"), ORDER, True)


def overlap():
    d = DATA / "overlap"
    phases = ("off1", "on1", "on2", "off2")
    records = {}
    total = defaultdict(list)
    reference = list(read_jsonl(DATA / "control" / "exposure.jsonl"))
    for phase in phases:
        mode = "early" if phase.startswith("on") else "barrier"
        rows = list(read_jsonl(d / (phase + ".jsonl")))
        if not summarize(reference, rows, DEV)["comparable"]:
            raise ValueError("overlap outputs changed")
        for r in rows:
            validate_payload(r)
            if r["workload"] != "L":
                records[phase, r["workload"], r["trial"], r["index"]] = (r, mode)
    spans = defaultdict(list)
    with (d / "spans.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["phase"] not in phases or row["workload"] == "L":
                continue
            r, mode = records.pop(
                (row["phase"], row["workload"], int(row["trial"]), int(row["index"]))
            )
            s = {k: int(v) for k, v in row.items() if k.endswith("_ns")}
            if (
                row["mode"] != mode
                or s["stream_ns"] != r["content_ns"][-1] - r["content_ns"][0]
                or not 0 <= s["intersection_ns"] <= min(s["read_ns"], s["compute_ns"])
                or s["read_ns"] + s["compute_ns"] - s["intersection_ns"] > s["layer_ns"]
                or not 0 < s["layer_ns"] <= s["stream_ns"]
                or (mode == "barrier" and s["intersection_ns"])
            ):
                raise ValueError("invalid span counters")
            total[mode].append(r)
            spans[mode].append(s)
    if records:
        raise ValueError("missing span receipts")
    report = {}
    for k in ("barrier", "early"):
        w = spans[k]
        durations = {field: sum(x[field] for x in w) / 1e9 / len(w) for field in w[0]}
        report[k] = dict(
            block_stats(total[k]),
            read_overlap=durations["intersection_ns"] / durations["read_ns"],
            mean_seconds={i[:-3]: v for i, v in durations.items()},
        )
    return report


def cycles():
    folder = DATA / "port"
    with (folder / "meter.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for r in read_jsonl(folder / "exposure.jsonl"):
        if r["workload"] == "L":
            continue
        validate_payload(r)
        w = r["workload"]
        current = [x for x in rows if x["workload"] == w]
        t = [x for x in current if x["graph"] == "target"]
        d = [x for x in current if x["graph"] == "draft"]
        steps = r["completion_tokens"] - 1 - r["accepted"]
        if (
            not t
            or not d
            or not steps
            or sum(int(x["graphs"]) for x in t) != steps
            or sum(int(x["graphs"]) * (int(x["positions"]) - 1) for x in t)
            != r["draft_tokens"]
            or sum(int(x["graphs"]) for x in t if int(x["positions"]) > 1)
            != sum(int(x["graphs"]) for x in d)
        ):
            raise ValueError("verification counts differ from server usage")
        for a in current:
            if int(a["duration_ns"]) != sum(
                int(v) for k, v in a.items() if k.endswith("_ns") and k != "duration_ns"
            ):
                raise ValueError("unbalanced graph duration")

        def per_cycle(items, key):
            return sum(int(x[key]) for x in items) * 1e-6 / steps

        wall = (r["content_ns"][-1] - r["content_ns"][0]) / 1e6 / steps
        routed = per_cycle(t, "gate_up_ns") + per_cycle(t, "down_ns")
        result[w] = dict(
            cycles=steps,
            stream_ms_per_cycle=wall,
            budget_ms_per_cycle=(r["completion_tokens"] - 1) * 1000 / 31 / steps,
            target_ms_per_cycle=per_cycle(t, "duration_ns"),
            target_routed_ms_per_cycle=routed,
            draft_ms_per_cycle=per_cycle(d, "duration_ns"),
            residual_ms_if_target_routing_were_free=wall - routed,
        )
    if list(result) != DEV:
        raise ValueError("missing metered case")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--section",
        choices=["heldout", "overlap", "cycles", "development"],
        default="heldout",
    )
    p.add_argument("--control", default="ram-reference")
    p.add_argument("--candidate", default="blended")
    args = p.parse_args()
    verify_source()
    if args.section == "development":
        report = pair_summary(
            [(DATA / args.control, DEV)], [(DATA / args.candidate, DEV)], DEV
        )
    else:
        report = {"heldout": heldout, "overlap": overlap, "cycles": cycles}[
            args.section
        ]()
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("comparable", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
