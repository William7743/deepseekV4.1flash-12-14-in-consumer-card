"""Compare two complete, sanitized first-use phases offline.

Each file alternates one coding request and a two-request long trial. Times
are request-relative except for the trial-relative issue and body offsets.
Differences are candidate minus control. No receipt is filtered out.
"""

import argparse
import json
import re
import statistics
from collections import defaultdict

from continuation_pairs import MATCH_FIELDS, metrics, read_jsonl, validate_row
from switch_windows import ram_references, references

CODE = re.compile(r"[dh](?:0[1-9]|1[0-2])")
CODE_FIELDS = (
    "payload_sha256",
    "text_sha256",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "events",
)
MEASURES = (
    "median_ttft_s",
    "median_decode_tokens_s",
    "median_ttot_s",
    "median_after_last_text_s",
    "p95_gap_ms",
    "mean_interval_ms",
    "read_bytes",
    "prefill_bytes",
    "decode_bytes",
    "slot_read_bytes",
)
WIN_MEASURES = (
    "median_ttft_s",
    "median_decode_tokens_s",
    "median_ttot_s",
    "median_after_last_text_s",
    "p95_gap_ms",
    "mean_interval_ms",
)


def validate_phase(rows, expected=None, require_heldout=False):
    """Validate structure and clocks. Return ordered request groups."""
    groups = []
    current = []
    for number, row in enumerate(rows, 1):
        try:
            validate_row(row)
            workload = row.get("workload")
            if workload != "L" and not (
                isinstance(workload, str) and CODE.fullmatch(workload)
            ):
                raise ValueError("invalid workload")
            if not re.fullmatch(r"[a-z0-9_-]+", row["mode"]):
                raise ValueError("invalid mode")
            for field in (
                "epoch",
                "slot_read_bytes",
                "prefill_bytes",
                "decode_bytes",
                "issue_offset_ns",
                "through_body_ns",
            ):
                if type(row.get(field)) is not int or row[field] < 0:
                    raise ValueError(f"invalid {field}")
            if row["read_bytes"] != row["prefill_bytes"] + row["decode_bytes"]:
                raise ValueError("read_bytes must equal prefill_bytes + decode_bytes")
            if row["issue_offset_ns"] < row["restore_ms"] * 1e6:
                raise ValueError("request issued before restore completed")
            if row["through_body_ns"] < row["issue_offset_ns"] + row["total_ns"]:
                raise ValueError("through_body_ns precedes request total")
            if workload != "L" and (
                row["cached_tokens"] or not 2 <= row["completion_tokens"] <= 128
            ):
                raise ValueError("invalid coding token counts")
            if current and row["trial"] != current[0]["trial"]:
                groups.append(current)
                current = []
            if not current:
                if row["trial"] != len(groups):
                    raise ValueError("trials must start at 0 and be consecutive")
                if groups and row["epoch"] <= groups[-1][0]["epoch"]:
                    raise ValueError("epochs must strictly increase")
            else:
                for field in (
                    "workload",
                    "epoch",
                    "mode",
                    "restore_ms",
                    "slot_read_bytes",
                ):
                    if row[field] != current[0][field]:
                        raise ValueError(f"inconsistent {field} within trial")
                if row["issue_offset_ns"] < current[-1]["through_body_ns"]:
                    raise ValueError("requests overlap")
            if row["index"] != len(current) + 1 or len(current) >= (
                2 if workload == "L" else 1
            ):
                raise ValueError("invalid request index")
            current.append(row)
        except ValueError as exc:
            raise ValueError(f"record {number}: {exc}") from exc
    if current:
        groups.append(current)
    if not groups or len(groups) % 2:
        raise ValueError("expected nonempty coding/long trial pairs")
    codes = []
    for i, group in enumerate(groups):
        name = group[0]["workload"]
        if i % 2:
            if name != "L" or len(group) != 2:
                raise ValueError("expected complete long trial")
        else:
            if name == "L" or len(group) != 1:
                raise ValueError("expected coding trial")
            codes.append(name)
    if len(set(codes)) != len(codes) or len({c[0] for c in codes}) != 1:
        raise ValueError("coding IDs must be unique and from one phase")
    if expected is not None and codes != list(expected):
        raise ValueError(f"unexpected coding order: {codes}")
    if require_heldout and set(codes) != {f"h{i:02}" for i in range(1, 13)}:
        raise ValueError("held-out phase must contain exactly h01..h12")
    return groups


def request_metrics(row):
    result = metrics([row])
    result.update(
        {
            "median_after_last_text_s": (row["total_ns"] - row["content_ns"][-1]) / 1e9,
            "mean_interval_ms": result["median_itl_ms"],
            **{
                k: row[k]
                for k in (
                    "read_bytes",
                    "prefill_bytes",
                    "decode_bytes",
                    "slot_read_bytes",
                )
            },
        }
    )
    return result


def differences(a, b, fields):
    return [field for field in fields if a[field] != b[field]]


def delta(a, b):
    return {
        k: b[k] - a[k] if a[k] is not None and b[k] is not None else None
        for k in MEASURES
    }


def summarize(control, candidate, expected=None, require_heldout=False):
    left = validate_phase(control, expected, require_heldout)
    right = validate_phase(candidate, expected, require_heldout)
    left_codes = [g[0]["workload"] for g in left[::2]]
    right_codes = [g[0]["workload"] for g in right[::2]]
    if left_codes != right_codes:
        raise ValueError("coding order differs between phases")
    diagnostics, coding, longs = [], [], []
    rates = [[], []]
    wins = dict.fromkeys(WIN_MEASURES, 0)
    for i, code in enumerate(left_codes):
        a, b = left[2 * i][0], right[2 * i][0]
        mismatch = differences(a, b, CODE_FIELDS)
        if mismatch:
            diagnostics.append({"workload": code, "differences": mismatch})
        am, bm = request_metrics(a), request_metrics(b)
        rates[0].append(am["median_decode_tokens_s"])
        rates[1].append(bm["median_decode_tokens_s"])
        d = delta(am, bm)
        outcomes = None
        if not mismatch:
            outcomes = {}
            for key in WIN_MEASURES:
                win = d[key] > 0 if key == "median_decode_tokens_s" else d[key] < 0
                wins[key] += int(win)
                outcomes[key] = (
                    "candidate" if win else "tie" if d[key] == 0 else "control"
                )
        coding.append(
            {
                "workload": code,
                "control": am,
                "candidate": bm,
                "differences": mismatch,
                "delta": None if mismatch else d,
                "outcomes": outcomes,
            }
        )
        for a, b in zip(left[2 * i + 1], right[2 * i + 1]):
            pair_differences = differences(a, b, MATCH_FIELDS)
            for label, row in (("control", a), ("candidate", b)):
                cached = row["cached_tokens"]
                ref = (
                    references()["L", row["index"]]
                    if cached == 132159
                    else ram_references()[row["index"]]
                    if cached == 132223
                    else None
                )
                mismatch = (
                    differences(row, ref, MATCH_FIELDS)
                    if ref is not None
                    else ["unsupported_cached_tokens"]
                )
                if mismatch:
                    diagnostics.append(
                        {
                            "after": code,
                            "index": row["index"],
                            "side": label,
                            "differences": mismatch,
                        }
                    )
                    pair_differences.extend(f"{label}:{k}" for k in mismatch)
            if pair_differences:
                diagnostics.append(
                    {
                        "after": code,
                        "index": a["index"],
                        "differences": pair_differences,
                    }
                )
            am, bm = request_metrics(a), request_metrics(b)
            longs.append(
                {
                    "after": code,
                    "index": a["index"],
                    "control_cached_tokens": a["cached_tokens"],
                    "candidate_cached_tokens": b["cached_tokens"],
                    "control": am,
                    "candidate": bm,
                    "differences": pair_differences,
                    "delta": None if pair_differences else delta(am, bm),
                }
            )
    run = {}
    for label, values in zip(("control", "candidate"), rates):
        run[label] = {
            "coding_cases": len(values),
            "min_decode_tokens_s": min(values),
            "median_decode_tokens_s": statistics.median(values),
            "count_at_least_31": sum(v >= 31 for v in values),
        }
    long_summary = []
    grouped = defaultdict(list)
    for pair in longs:
        grouped[
            pair["index"],
            pair["control_cached_tokens"],
            pair["candidate_cached_tokens"],
        ].append(pair)

    def median_values(values):
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else None

    for (index, ac, bc), pairs in sorted(grouped.items()):
        valid = all(p["delta"] is not None for p in pairs)
        long_summary.append(
            {
                "index": index,
                "control_cached_tokens": ac,
                "candidate_cached_tokens": bc,
                "pairs": len(pairs),
                "control": {
                    k: median_values(p["control"][k] for p in pairs) for k in MEASURES
                },
                "candidate": {
                    k: median_values(p["candidate"][k] for p in pairs) for k in MEASURES
                },
                "median_paired_delta": {
                    k: median_values(p["delta"][k] for p in pairs) for k in MEASURES
                }
                if valid
                else None,
            }
        )
    return {
        "comparable": not diagnostics,
        "diagnostics": diagnostics,
        "run": run,
        "coding_candidate_wins": dict(wins),
        "coding": coding,
        "long": longs,
        "long_summary": long_summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--expect", help="comma-separated coding IDs in expected order")
    parser.add_argument("--require-heldout", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    args = parser.parse_args(argv)
    try:
        result = summarize(
            read_jsonl(args.control),
            read_jsonl(args.candidate),
            args.expect.split(",") if args.expect else None,
            args.require_heldout,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))
    return 0 if result["comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
