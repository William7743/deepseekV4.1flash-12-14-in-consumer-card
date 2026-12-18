"""Compare two sanitized schedules. Times are request-relative; deltas are candidate minus control."""

import argparse
import json
import statistics
import sys
from collections import defaultdict

from continuation_pairs import metrics, read_jsonl, validate_row

SHORT = ({f"d{i:02}" for i in range(1, 13)} | {f"n{i:02}" for i in range(1, 7)}
         | {f"v{i:02}" for i in range(1, 5)}
         | {f"i{i:02}" for i in range(1, 5)}
         | {f"p{i:02}" for i in range(1, 5)}
         | {f"u{i:02}" for i in range(1, 5)})
A = {f"A{i}" for i in (128, 512, 1280, 1536, 4096, 64, 256, 1024)}
MATCH = ("workload", "payload_sha256", "text_sha256", "prompt_tokens",
         "cached_tokens", "completion_tokens", "events")
MEASURES = ("ttft_s", "tpot_ms", "p95_gap_ms", "tokens_s", "total_s",
            "prefill_bytes", "decode_bytes")


def load_phase(rows):
    result = {}
    trials = defaultdict(list)
    previous = -1
    for row in rows:
        # A separate CPU sampler accidentally reused the restore timer's
        # local variable. Accept an explicitly missing duration only with
        # evidence of the independently recorded whole-pair clock.
        sampled = (isinstance(row, dict) and "quota_window_ns" in row
                   and "restore_ms" in row and row["restore_ms"] is None)
        if sampled:
            fields = ("quota_window_ns", "issue_offset_ns", "through_body_ns", "total_ns")
            if (row.get("workload") != "L" or
                    any(type(row.get(k)) is not int or row[k] <= 0 for k in fields) or
                    row["issue_offset_ns"] + row["total_ns"] > row["through_body_ns"] or
                    row["quota_window_ns"] >= row["through_body_ns"]):
                raise ValueError("invalid alternate wall clock")
        validate_row(row, require_restore_timer=not sampled)
        w = row.get("workload")
        if not isinstance(w, str) or w not in SHORT | A | {"C", "L"}:
            raise ValueError("invalid workload")
        for field in ("prefill_bytes", "decode_bytes"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"invalid {field}")
        if row["read_bytes"] != row["prefill_bytes"] + row["decode_bytes"]:
            raise ValueError("inconsistent read bytes")
        trial, index = row["trial"], row["index"]
        if trial < previous or (trial, index) in result:
            raise ValueError("unordered or duplicate request")
        previous = trial
        result[trial, index] = row
        trials[trial].append(row)
    if not trials:
        raise ValueError("empty phase")
    for trial, group in trials.items():
        w = group[0]["workload"]
        if any(r["workload"] != w for r in group):
            raise ValueError(f"inconsistent workload in trial {trial}")
        if [r["index"] for r in group] != ([1, 2] if w == "L" else [1]):
            raise ValueError(f"invalid indices in trial {trial}")
    return result


def row_metrics(row):
    base = metrics([row])
    times = row["content_ns"]
    return dict(zip(MEASURES, (
        base["median_ttft_s"], base["median_itl_ms"], base["p95_gap_ms"],
        base["median_decode_tokens_s"], base["median_ttot_s"],
        row["prefill_bytes"], row["decode_bytes"],
    ))) | {"after_last_text_s": (row["total_ns"] - times[-1]) / 1e9}


def group_name(row):
    w = row["workload"]
    if w in SHORT:
        return "code"
    if w == "C":
        return "known"
    if w == "L":
        return f"L{row['index']}_cached{row['cached_tokens']}"
    return w


def compare(control, candidate, *, require_drafts=False):
    a, b = load_phase(control), load_phase(candidate)
    diagnostics = []
    pairs = []
    groups = defaultdict(list)
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            diagnostics.append({"trial": key[0], "index": key[1], "differences": ["missing_request"]})
            continue
        left, right = a[key], b[key]
        checks = MATCH + (("draft_tokens", "accepted") if require_drafts else ())
        diff = [field for field in checks if left[field] != right[field]]
        if diff:
            diagnostics.append({"trial": key[0], "index": key[1], "differences": diff})
        lm, rm = row_metrics(left), row_metrics(right)
        item = {"trial": key[0], "index": key[1], "workload": left["workload"],
                "cached_tokens": left["cached_tokens"], "differences": diff,
                "control": lm, "candidate": rm,
                "draft_delta": right["draft_tokens"] - left["draft_tokens"],
                "accepted_delta": right["accepted"] - left["accepted"],
                "speed_change_pct": (rm["tokens_s"] / lm["tokens_s"] - 1) * 100
                if lm["tokens_s"] and rm["tokens_s"] is not None else None}
        pairs.append(item)
        if not diff:
            groups[group_name(left)].append((left, right, lm, rm))
    summaries = {}
    for name, rows in sorted(groups.items()):
        arms = []
        for pos in (0, 1):
            values = [r[pos + 2] for r in rows]
            med = {}
            for field in (*MEASURES, "after_last_text_s"):
                samples = [v[field] for v in values if v[field] is not None]
                med[field] = statistics.median(samples) if samples else None
            med["pooled_p95_gap_ms"] = metrics([r[pos] for r in rows])["p95_gap_ms"]
            med["rate_ge_31"] = sum(v["tokens_s"] is not None and v["tokens_s"] >= 31 for v in values)
            arms.append(med)
        delta = {k: arms[1][k] - arms[0][k]
                 if arms[0][k] is not None and arms[1][k] is not None else None
                 for k in arms[0] if k != "rate_ge_31"}
        wins = {}
        for field in ("ttft_s", "tpot_ms", "p95_gap_ms", "tokens_s", "total_s"):
            wins[field] = sum(
                left[field] is not None and right[field] is not None
                and (right[field] > left[field] if field == "tokens_s" else right[field] < left[field])
                for _, _, left, right in rows
            )
        base, cand = arms[0]["tokens_s"], arms[1]["tokens_s"]
        summaries[name] = {"pairs": len(rows), "control": arms[0], "candidate": arms[1],
                           "delta": delta, "speed_change_pct": (cand / base - 1) * 100
                           if base and cand is not None else None, "candidate_wins": wins}
    # A convenient subset can look like a win after a failed answer has
    # disappeared. Permit per-row diagnostics but never rank a partial cohort.
    return {"comparable": not diagnostics, "diagnostics": diagnostics, "rows": pairs,
            "groups": summaries if not diagnostics else {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--require-drafts", action="store_true",
                        help="also match draft counts and accepted proposals")
    args = parser.parse_args()
    try:
        result = compare(read_jsonl(args.control), read_jsonl(args.candidate),
                         require_drafts=args.require_drafts)
    except (OSError, ValueError, OverflowError, RecursionError):
        # Paths and parser messages may contain untrusted input.
        print(json.dumps({"comparable": False, "error": "invalid or unreadable phase"}))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0 if result["comparable"] else 1


if __name__ == "__main__":
    sys.exit(main())
