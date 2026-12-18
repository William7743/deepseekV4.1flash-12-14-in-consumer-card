"""Summarize offline continuation receipts, keeping each request index separate.

Each index uses its first control receipt as the fixed output reference. Events
are treated as token intervals, as required by the receipt protocol. Matched
receipts must agree on hashes, usage, speculative counts and event count.
"""

import argparse
import json
import math
import re
import statistics
from collections import defaultdict

MATCH_FIELDS = (
    "payload_sha256", "text_sha256", "prompt_tokens", "cached_tokens",
    "completion_tokens", "draft_tokens", "accepted", "events",
)
COUNTS = (
    "trial", "index", "prompt_tokens", "cached_tokens", "completion_tokens",
    "events", "done_ns", "total_ns", "read_bytes", "draft_tokens", "accepted",
)


def _check_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite value")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)


def validate_row(row, *, require_restore_timer=True):
    """Reject incomplete or internally inconsistent receipts."""
    if not isinstance(row, dict):
        raise ValueError("record must be an object")
    _check_finite(row)
    for field in COUNTS:
        value = row.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {field}")
    if not isinstance(row.get("mode"), str) or not row["mode"]:
        raise ValueError("invalid mode")
    for field in ("payload_sha256", "text_sha256"):
        if not isinstance(row.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", row[field]):
            raise ValueError(f"invalid {field}")
    restore = row.get("restore_ms")
    if require_restore_timer or restore is not None:
        if type(restore) not in (int, float) or not math.isfinite(restore) or restore < 0:
            raise ValueError("invalid restore_ms")
    times = row.get("content_ns")
    if not isinstance(times, list) or not times or len(times) != row["events"]:
        raise ValueError("invalid content_ns or event count")
    if row["events"] != row["completion_tokens"]:
        raise ValueError("events must equal completion_tokens")
    previous = 0
    for timestamp in times:
        if type(timestamp) is not int or timestamp <= previous:
            raise ValueError("content_ns must be positive, strictly increasing integer nanoseconds")
        previous = timestamp
    if not previous <= row["done_ns"] <= row["total_ns"]:
        raise ValueError("invalid content/done/total ordering")
    if row["cached_tokens"] > row["prompt_tokens"]:
        raise ValueError("cached_tokens exceeds prompt_tokens")
    if row["accepted"] > row["draft_tokens"]:
        raise ValueError("accepted exceeds draft_tokens")


def metrics(rows):
    """Use event gaps for ITL and decode rate, pooling gaps for nearest-rank P95."""
    itls, rates, gaps = [], [], []
    for row in rows:
        times = row["content_ns"]
        if len(times) > 1:
            interval = (times[-1] - times[0]) / (len(times) - 1)
            itls.append(interval / 1e6)
            rates.append(1e9 / interval)
            gaps.extend(b - a for a, b in zip(times, times[1:]))
    gaps.sort()

    def median(values):
        return statistics.median(values) if values else None

    return {
        "requests": len(rows),
        "median_itl_ms": median(itls),
        "median_decode_tokens_s": median(rates),
        "p95_gap_ms": gaps[math.ceil(0.95 * len(gaps)) - 1] / 1e6 if gaps else None,
        "median_ttft_s": median([r["content_ns"][0] / 1e9 for r in rows]),
        "median_ttot_s": median([r["total_ns"] / 1e9 for r in rows]),
        "read_gb": sum(r["read_bytes"] for r in rows) / 1e9,
    }


def summarize(rows, control="0"):
    """Return per-index, per-mode statistics and per-receipt mismatch diagnostics.

    The zero-read subset requires the matched receipt itself to have zero read
    bytes. Missing controls and invalid receipts raise ValueError.
    """
    groups = defaultdict(list)
    seen = set()
    references = {}
    for number, row in enumerate(rows, 1):
        try:
            validate_row(row)
        except ValueError as exc:
            raise ValueError(f"record {number}: {exc}") from exc
        key = (row["trial"], row["index"])
        if key in seen:
            raise ValueError(f"duplicate (trial, index) {key}")
        seen.add(key)
        index, mode = row["index"], row["mode"]
        groups[index, mode].append(row)
        if mode == control:
            references.setdefault(index, row)

    diagnostics, results = [], []
    for (index, mode), group in sorted(groups.items()):
        if index not in references:
            raise ValueError(f"missing control {control!r} for index {index}")
        reference = references[index]
        matched = []
        for row in group:
            differences = [field for field in MATCH_FIELDS if row[field] != reference[field]]
            diagnostics.append({
                "index": index, "mode": mode, "trial": row["trial"],
                "reference_trial": reference["trial"], "differences": differences,
                "matched": not differences, "zero_read": row["read_bytes"] == 0,
            })
            if not differences:
                matched.append(row)
        results.append({
            "index": index, "mode": mode, "control": mode == control,
            "all": metrics(group), "matched": metrics(matched),
            "matched_zero_read": metrics([r for r in matched if r["read_bytes"] == 0]),
        })
    baselines = {g["index"]: g for g in results if g["control"]}
    comparisons = []
    for group in results:
        if group["control"]:
            continue
        baseline = baselines[group["index"]]
        deltas = {}
        for subset in ("all", "matched", "matched_zero_read"):
            deltas[subset] = {}
            for metric in ("median_itl_ms", "median_decode_tokens_s", "p95_gap_ms",
                           "median_ttft_s", "median_ttot_s", "read_gb"):
                value, base = group[subset][metric], baseline[subset][metric]
                deltas[subset][metric] = value - base if value is not None and base is not None else None
        comparisons.append({"index": group["index"], "mode": group["mode"],
                            "delta_vs_control": deltas})
    return {"control": control, "groups": results, "receipts": diagnostics,
            "comparisons": comparisons}


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"line {number}: {exc.msg}") from exc


def summarize_pairs(rows, control="0"):
    """Pair adjacent sorted trials and retain only reference-matched, zero-read pairs.

    Exclusion counts are per index and may overlap when a pair has multiple
    reasons. Paired deltas are candidate minus control, computed per request.
    """
    rows = list(rows)
    summarize(rows, control)  # Validate receipts and duplicate keys first.
    trials = defaultdict(dict)
    references = {}
    for row in rows:
        trials[row["trial"]][row["index"]] = row
        if row["mode"] == control:
            references.setdefault(row["index"], row)
    if not trials:
        raise ValueError("no trials")
    numbers = sorted(trials)
    if len(numbers) % 2 or any(b != a + 1 for a, b in zip(numbers, numbers[1:])):
        raise ValueError("trials must be consecutive and have even count")
    indices = set(trials[numbers[0]])
    modes = {}
    for trial in numbers:
        if set(trials[trial]) != indices:
            raise ValueError(f"inconsistent index set in trial {trial}")
        trial_modes = {row["mode"] for row in trials[trial].values()}
        if len(trial_modes) != 1:
            raise ValueError(f"inconsistent mode in trial {trial}")
        modes[trial] = trial_modes.pop()

    groups = {}
    diagnostics = []
    for left, right in zip(numbers[::2], numbers[1::2]):
        if (modes[left] == control) == (modes[right] == control):
            raise ValueError(f"pair {left}, {right} must contain control and candidate")
        base, candidate = (left, right) if modes[left] == control else (right, left)
        for index in sorted(indices):
            a, b = trials[base][index], trials[candidate][index]
            mode = modes[candidate]
            key = (index, mode)
            if key not in groups:
                groups[key] = {"pairs": [], "reasons": defaultdict(int), "excluded": 0}
            group = groups[key]
            reasons = set()
            for row in (a, b):
                for field in MATCH_FIELDS:
                    if row[field] != references[index][field]:
                        reasons.add("mismatch_" + field)
                if row["read_bytes"]:
                    reasons.add("read_bytes")
            diagnostics.append({"index": index, "mode": mode, "control_trial": base,
                                "candidate_trial": candidate, "reasons": sorted(reasons)})
            if reasons:
                group["excluded"] += 1
                for reason in reasons:
                    group["reasons"][reason] += 1
            else:
                group["pairs"].append((a, b))

    results = []
    for (index, mode), group in sorted(groups.items()):
        pairs = group["pairs"]
        deltas = defaultdict(list)
        for a, b in pairs:
            am, bm = metrics([a]), metrics([b])
            for metric in ("median_itl_ms", "median_decode_tokens_s", "p95_gap_ms",
                           "median_ttft_s", "median_ttot_s"):
                if am[metric] is not None and bm[metric] is not None:
                    deltas[metric].append(bm[metric] - am[metric])
        results.append({
            "index": index, "mode": mode, "retained_pairs": len(pairs),
            "excluded_pairs": group["excluded"], "exclusion_reasons": dict(group["reasons"]),
            "control": metrics([a for a, _ in pairs]),
            "candidate": metrics([b for _, b in pairs]),
            "median_paired_delta": {
                metric: statistics.median(deltas[metric]) if deltas[metric] else None
                for metric in ("median_itl_ms", "median_decode_tokens_s", "p95_gap_ms",
                               "median_ttft_s", "median_ttot_s")
            },
        })
    return {"control": control, "groups": results, "pairs": diagnostics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--control", default="0")
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    parser.add_argument("--pairs", action="store_true", help="analyze adjacent trial pairs")
    args = parser.parse_args(argv)
    try:
        analyze = summarize_pairs if args.pairs else summarize
        result = analyze(read_jsonl(args.file), args.control)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))


if __name__ == "__main__":
    main()
