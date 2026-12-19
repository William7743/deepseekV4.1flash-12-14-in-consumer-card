"""Audit the four first coding requests and their surrounding long requests.

Run with --data pointing to the routed-flow measurements directory. All times
are derived from receipt clocks. Each content event is treated as one token.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

DATA = Path(__file__).resolve().parents[1] / "measurements" / "routed-flow"
MATCH = ("workload", "payload_sha256", "text_sha256", "prompt_tokens",
         "cached_tokens", "completion_tokens", "events")
COUNTS = ("trial", "index", "epoch", "prompt_tokens", "cached_tokens",
          "completion_tokens", "events", "draft_tokens", "accepted", "headers_ns",
          "done_ns", "total_ns", "issue_offset_ns", "through_body_ns",
          "read_bytes", "prefill_bytes", "decode_bytes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows, tag, phase, group, *, cap=4, prefix="v", warmup_pairs=3):
    require(cap in (4, 5), "unexpected proposal limit")
    require(prefix in ("v", "i", "p", "q", "k", "u", "j", "z", "y", "w", "x") and
            (warmup_pairs in (2, 3) or (prefix=="k" and warmup_pairs==1)), "invalid schedule")
    if phase == "learn":
        sequence = ["L"] * warmup_pairs
    elif phase == "exposure":
        sequence = [f"{prefix}{group:02}", "L"]
    else:
        require(group == 4 and phase == "append", "unexpected appendix")
        sequence = ["A256", "A1536"]
    expected = [(i, j, w) for i, w in enumerate(sequence)
                for j in ([1, 2] if w == "L" else [1])]
    require(len(rows) == len(expected), "wrong request count")
    for r, (trial, index, w) in zip(rows, expected):
        require(isinstance(r, dict), "invalid receipt")
        require(all(type(r.get(k)) is int and r[k] >= 0 for k in COUNTS),
                "invalid counter")
        require((r["trial"], r["index"], r.get("workload"), r.get("mode"), r["epoch"])
                == (trial, index, w, tag, {"learn": 1, "exposure": 10,
                                           "append": 35}[phase] + trial),
                "wrong request order or identity")
        require(all(isinstance(r.get(k), str) and re.fullmatch(r"[0-9a-f]{64}", r[k])
                    for k in ("payload_sha256", "text_sha256")), "invalid hash")
        times = r.get("content_ns")
        require(isinstance(times, list) and len(times) == r["events"]
                == r["completion_tokens"] and len(times) >= 2
                and all(type(t) is int for t in times)
                and all(a < b for a, b in zip([0] + times, times)),
                "invalid content events")
        require(0 < r["headers_ns"] <= times[0] <= times[-1] <= r["done_ns"]
                <= r["total_ns"] and r["issue_offset_ns"] + r["total_ns"]
                <= r["through_body_ns"], "invalid clocks")
        require(r["read_bytes"] == r["prefill_bytes"] + r["decode_bytes"],
                "invalid read counters")
        require(r["accepted"] <= r["draft_tokens"]
                and r["accepted"] < r["completion_tokens"] - 1, "invalid acceptance")
        restore = r.get("restore_ms")
        require(type(restore) in (int, float) and math.isfinite(restore) and restore >= 0
                and (restore > 0) == (w == "L" or w.startswith("A")), "invalid restore")
        if w == "L":
            require(r["prompt_tokens"] == 132227 and r["cached_tokens"] in (132159, 132223)
                    and r["completion_tokens"] == (63 if index == 1 else 44),
                    "invalid long request")
        elif w.startswith("A"):
            require(r["prompt_tokens"] == 132159 + int(w[1:])
                    and r["cached_tokens"] == 132159 and r["completion_tokens"] == 48,
                    "invalid append request")
        else:
            require(r["cached_tokens"] == 0 and r["completion_tokens"] <= 128,
                    "invalid coding request")
            cycles = r["completion_tokens"] - 1 - r["accepted"]
            require(cycles >= (r["completion_tokens"] + cap - 1) // (cap + 1)
                    and r["draft_tokens"] <= cap * cycles, "invalid proposal cap")
    return rows


def metrics(rows):
    gaps = sorted(b - a for r in rows for a, b in zip(r["content_ns"], r["content_ns"][1:]))
    intervals = [(r["content_ns"][-1] - r["content_ns"][0]) /
                 (r["events"] - 1) for r in rows]
    med = statistics.median
    return {"requests": len(rows), "median_ttft_s": med(r["content_ns"][0] / 1e9 for r in rows),
            "median_itl_ms": med(t / 1e6 for t in intervals),
            "median_decode_tokens_s": med(1e9 / t for t in intervals),
            "pooled_p95_gap_ms": gaps[math.ceil(.95 * len(gaps)) - 1] / 1e6,
            "median_http_s": med(r["total_ns"] / 1e9 for r in rows),
            "sum_http_s": sum(r["total_ns"] for r in rows) / 1e9,
            "median_through_body_s": med(r["through_body_ns"] / 1e9 for r in rows)}


def summarize(pairs):
    a, b = zip(*pairs)
    left, right = metrics(a), metrics(b)
    wins = {}
    for field, reverse in (("ttft", False), ("itl", False), ("rate", True),
                           ("http", False), ("through_body", False)):
        def value(r):
            if field == "ttft":
                return r["content_ns"][0]
            if field in ("itl", "rate"):
                interval = (r["content_ns"][-1] - r["content_ns"][0]) / (r["events"] - 1)
                return 1e9 / interval if field == "rate" else interval
            return r["total_ns" if field == "http" else "through_body_ns"]
        wins[field] = sum(value(y) > value(x) if reverse else value(y) < value(x)
                          for x, y in pairs)
    paired_deltas = []
    for x, y in pairs:
        xm, ym = metrics([x]), metrics([y])
        paired_deltas.append({k: ym[k] - xm[k] for k in xm if k != "requests"})
    return {"base": left, "new": right,
            "rate_change_pct": 100 * (right["median_decode_tokens_s"] /
                                      left["median_decode_tokens_s"] - 1),
            "new_minus_base":
            {k: right[k] - left[k] for k in left if k != "requests"},
            "median_paired_delta": {k: statistics.median(d[k] for d in paired_deltas)
                                    for k in paired_deltas[0]},
            "new_wins": wins}


def cycle_budget(r, cap=4):
    n = r["completion_tokens"] - 1
    cycles = n - r["accepted"]
    ms = (r["content_ns"][-1] - r["content_ns"][0]) / 1e6
    budget = 1000 * n / (31 * cycles)
    return {"cycles": cycles, "minimum_cycles": (n + cap) // (cap + 1),
            "tokens_per_cycle": n / cycles, "measured_ms_per_cycle": ms / cycles,
            "budget_ms_per_cycle_at_31": budget,
            "target_decode_seconds_at_31": n / 31,
            "required_time_reduction": max(0, 1 - 1000 * n / (31 * ms))}


def audit(data=DATA, allow_draft_differences=False):
    pairs, diagnostics, seen = [], [], set()
    for group in range(1, 5):
        if group != 4:
            require(not any((Path(data) / f"v{group}x{arm}" / "append.jsonl").exists()
                            for arm in ("base", "new")), "unexpected appendix")
        for phase in ("learn", "exposure", "append"):
            if phase == "append" and group != 4:
                continue
            arms = []
            for arm in ("base", "new"):
                tag = f"v{group}x{arm}"
                with (Path(data) / tag / f"{phase}.jsonl").open(encoding="utf8") as f:
                    rows = [json.loads(line) for line in f if line.strip()]
                arms.append(validate(rows, tag, phase, group))
            for a, b in zip(*arms):
                coding = a["workload"] == f"v{group:02}"
                if coding:
                    require(a["payload_sha256"] not in seen, "repeated coding payload")
                    seen.add(a["payload_sha256"])
                fields = MATCH + (() if coding and allow_draft_differences
                                  else ("draft_tokens", "accepted"))
                diff = [k for k in fields if a[k] != b[k]]
                if diff:
                    diagnostics.append({"group": group, "phase": phase, "trial": a["trial"],
                                        "index": a["index"], "differences": diff})
                pairs.append((group, phase, a, b))
    # Never produce speed comparisons from a partial or mismatched cohort.
    if diagnostics:
        return {"comparable": False, "diagnostics": diagnostics, "groups": {}}
    code = [(a, b) for _, phase, a, b in pairs if phase == "exposure" and a["workload"] != "L"]
    long = [(a, b) for _, phase, a, b in pairs
            if phase == "exposure" and a["workload"] == "L"]
    warm = [(a, b) for _, phase, a, b in pairs if phase == "learn"]
    require(len(long) == 8 and len(warm) == 24, "invalid phase sizes")
    require(len(code) == 4 and len(seen) == 4, "missing coding requests")
    groups = {"code": summarize(code), "long": summarize(long), "warmup": summarize(warm),
              "long_pair_return": summarize([(a, b) for a, b in long if a["index"] == 2])}
    for key in sorted({(a["index"], a["cached_tokens"]) for a, _ in long}):
        groups[f"L{key[0]}_cached{key[1]}"] = summarize(
            [(a, b) for a, b in long if (a["index"], a["cached_tokens"]) == key])
    for _, phase, a, b in pairs:
        if phase == "append":
            groups[a["workload"]] = summarize([(a, b)])
    eligible = (not allow_draft_differences
                and groups["code"]["new_minus_base"]["median_itl_ms"] < 0
                and groups["long"]["new_minus_base"]["median_decode_tokens_s"] >= 0
                and groups["long_pair_return"]["new_minus_base"]["median_through_body_s"] <= 0)
    return {"comparable": True, "diagnostics": [], "groups": groups,
            "passes_rollout_gate": eligible,
            "target_reached": groups["code"]["new"]["median_decode_tokens_s"] >= 31
            and all(metrics([b])["median_decode_tokens_s"] >= 31 for _, b in code),
            "matched": {p: sum(phase == p for _, phase, _, _ in pairs)
                        for p in ("learn", "exposure", "append")},
            "cases": [{"name": a["workload"], "base": metrics([a]), "new": metrics([b]),
                       "base_budget": cycle_budget(a), "new_budget": cycle_budget(b),
                       "draft_delta": b["draft_tokens"] - a["draft_tokens"],
                       "accepted_delta": b["accepted"] - a["accepted"]} for a, b in code],
            "returns": [{"group": g, "phase": phase,
                         "base_s": a["through_body_ns"] / 1e9,
                         "new_s": b["through_body_ns"] / 1e9}
                        for g, phase, a, b in pairs
                        if phase == "exposure" and a["workload"] == "L" and a["index"] == 2]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--allow-draft-differences", action="store_true")
    args = parser.parse_args()
    try:
        result = audit(args.data, args.allow_draft_differences)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        result = {"comparable": False, "error": "invalid or unreadable receipts"}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
