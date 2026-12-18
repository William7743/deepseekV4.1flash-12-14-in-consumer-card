"""Check the new question set separately from the prior controlled rounds."""
import hashlib
import json
from pathlib import Path
import statistics

from routed_flow import MATCH, cycle_budget, metrics, require, summarize, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements" / "async-experts"


def rows(data, tag, phase):
    lines = (data / tag / (phase + ".jsonl")).read_text(encoding="utf8").splitlines()
    return [json.loads(x) for x in lines]


def check_group(data, manifest, number):
    arm = manifest["mode"]
    require(arm in ("strict", "width"), "unknown comparison")
    count = manifest["warmup_pairs"]
    result = {"warm": [], "long": [], "code": [], "differences": []}
    cap = 5 if arm == "width" else 4
    for phase in ("learn", "exposure"):
        pair = []
        for side in ("base", "new"):
            tag = f"i{number}x{side}"
            pair.append(validate(rows(data, tag, phase), tag, phase, number, prefix="i",
                                 warmup_pairs=count, cap=cap if side == "new" else 4))
        for x, y in zip(*pair):
            is_code = x["workload"] != "L"
            keys = MATCH if is_code and arm == "width" else MATCH + ("accepted", "draft_tokens")
            bad = [k for k in keys if x[k] != y[k]]
            if bad:
                result["differences"].append([number, phase, x["index"], bad])
            elif phase == "learn":
                result["warm"].append((x, y))
            else:
                result["code" if is_code else "long"].append((x, y))
    return result


def audit(data=DATA):
    plan = json.loads((data / "frozen52.json").read_text(encoding="utf8"))
    digest = (ROOT / "scripts" / "fresh_io_cases.py").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(digest).hexdigest() == plan["questions"], "question set changed")
    require([q["tag"] for q in plan["runs"]] ==
            ["i1xbase", "i1xnew", "i2xnew", "i2xbase", "i3xnew", "i3xbase", "i4xbase", "i4xnew"],
            "unexpected order")
    groups = [check_group(data, plan, i) for i in range(1, 5)]
    diag = [d for g in groups for d in g["differences"]]
    if diag:
        return dict(comparable=False, differences=diag)
    code = [item for g in groups for item in g["code"]]
    long = [item for g in groups for item in g["long"]]
    warm = [item for g in groups for item in g["warm"]]
    require(len(warm) == 8 * plan["warmup_pairs"] and len(long) == 8 and len(code) == 4,
            "cohort is incomplete")
    require(len({a["payload_sha256"] for a, _ in code}) == 4, "duplicate inputs")
    summary, history = summarize(code), summarize(long)
    pairs = summarize([(x, y) for x, y in long if x["index"] == 2])
    eligible = (history["new_minus_base"]["median_decode_tokens_s"] >= 0
                and pairs["new_minus_base"]["median_through_body_s"] <= 0)
    cap = 5 if plan["mode"] == "width" else 4
    workload = []
    for a, b in code:
        budget = cycle_budget(b, cap)
        perfect_cost = 1000 * (b["completion_tokens"] - 1) / (31 * budget["minimum_cycles"])
        workload.append(dict(name=a["workload"], prompt_tokens=a["prompt_tokens"],
                             output_tokens=b["completion_tokens"], base=metrics([a]), new=metrics([b]),
                             accepted=[a["accepted"], b["accepted"]],
                             proposed=[a["draft_tokens"], b["draft_tokens"]],
                             decode_gb=[x["decode_bytes"] / 1e9 for x in (a, b)],
                             base_budget=cycle_budget(a), new_budget=budget,
                             perfect_acceptance_budget_ms_per_cycle=perfect_cost))
    reached = sum(x["new"]["median_decode_tokens_s"] >= 31 for x in workload)
    return dict(comparable=True, count_at_31=reached, long_guard=eligible,
                target_reached=eligible and reached == 4, questions=workload,
                code=summary, long=history, returns=pairs, warmup=summarize(warm),
                median_decode_gb=[statistics.median(c["decode_gb"][i] for c in workload)
                                  for i in (0, 1)])


if __name__ == "__main__":
    outcome = audit()
    print(json.dumps(outcome, indent=2, allow_nan=False))
    raise SystemExit(0 if outcome["comparable"] else 1)
