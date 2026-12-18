"""Recheck the locked experiment. Run from any directory, without a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

from continuation_pairs import metrics, read_jsonl
from schedule_pairs import compare, load_phase, row_metrics

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from compare_agentx import digest  # noqa: E402
import transfer_cases  # noqa: E402

DATA = REPO / "measurements" / "lookahead"
LOCK = "bc18bbad08b94f8ba8d3e5229b549a169c7da48adb935fede612167eb5d1195f"
EPOCHS = {"learn": 1, "exposure": 10, "append": 35}
PLAN = ("a27base", "a27trial", "b27trial", "b27base")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def layout(directory):
    raw = (directory / "lock27.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == LOCK, "plan was modified")
    meta = json.loads(raw)
    src = (REPO / "scripts/transfer_cases.py").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(src).hexdigest() == meta["source_sha256"], "question set changed")
    steps = meta["steps"]
    require(tuple(row["tag"] for row in steps) == PLAN, "unexpected process order")
    require([s["profile"] for s in steps] == ["base", "combined27", "combined27", "base"],
            "unexpected build order")
    return {s["tag"]: s for s in steps}


def check_schedule(rows, order, label, phase):
    load_phase(rows)
    expected = [(i, idx, w) for i, w in enumerate(order.split(","))
                for idx in ([1, 2] if w == "L" else [1])]
    require(expected == [(r["trial"], r["index"], r["workload"]) for r in rows],
            "incomplete or reordered period")
    for r in rows:
        w = r["workload"]
        require(r["mode"] == label and r["epoch"] == EPOCHS[phase] + r["trial"],
                "unexpected profile or phase")
        require(0 < r["headers_ns"] <= r["content_ns"][0] and
                r["through_body_ns"] >= r["issue_offset_ns"] + r["total_ns"],
                "invalid arrival or completion")
        require(r["completion_tokens"] > 1 + r["accepted"], "impossible speculative count")
        if w == "L":
            require(r["prompt_tokens"] == 132227 and r["cached_tokens"] in (132159, 132223)
                    and r["completion_tokens"] == (63 if r["index"] == 1 else 44),
                    "unexpected long continuation")
        elif w.startswith("A"):
            require(r["prompt_tokens"] == 132159 + int(w[1:]) and r["cached_tokens"] == 132159
                    and r["completion_tokens"] == 48, "invalid suffix or output length")
        else:
            require(w in transfer_cases.CASES and
                    digest(transfer_cases.payload(w)) == r["payload_sha256"],
                    "unrecognized coding input")
            require(r["cached_tokens"] == 0 and 2 <= r["completion_tokens"] <= 128,
                    "coding request has prefix reuse or wrong length")
        require((r["restore_ms"] > 0) == (w == "L" or w.startswith("A")),
                "missing or unexpected restore")
    return rows


def paired(control, candidate):
    result = compare(control, candidate, require_drafts=True)
    require(result["comparable"], "unmatched pair: " + str(result["diagnostics"]))
    return result


def summarize(pairs):
    require(bool(pairs), "empty group")
    result = {}
    for arm, rows in zip(("base", "trial"), zip(*pairs)):
        stats = metrics(rows)
        stats["rate_ge_31"] = sum(row_metrics(r)["tokens_s"] >= 31 for r in rows)
        stats["median_prefill_read_gb"] = statistics.median(r["prefill_bytes"] for r in rows) / 1e9
        stats["median_after_first_read_gb"] = statistics.median(r["decode_bytes"] for r in rows) / 1e9
        stats["sum_http_s"] = sum(r["total_ns"] for r in rows) / 1e9
        stats["median_with_restore_s"] = statistics.median(r["through_body_ns"] for r in rows) / 1e9
        result[arm] = stats
    result["wins"] = {}
    for metric in ("ttft_s", "tpot_ms", "tokens_s", "total_s", "p95_gap_ms"):
        diffs = [row_metrics(b)[metric] - row_metrics(a)[metric] for a, b in pairs]
        result["wins"][metric] = sum(d > 0 if metric == "tokens_s" else d < 0 for d in diffs)
    return result


def trial(directory=DATA):
    plan = layout(directory)
    matched = {p: [] for p in EPOCHS}
    for group in ("a", "b"):
        for phase in EPOCHS:
            arms = []
            for arm in ("base", "trial"):
                key = f"{group}27{arm}"
                column = "learning" if phase == "learn" else phase
                rows = list(read_jsonl(directory / key / f"{phase}.jsonl"))
                arms.append(check_schedule(rows, plan[key][column], key, phase))
            paired(*arms)
            matched[phase].extend(zip(*arms))
    code = [p for p in matched["exposure"] if p[0]["workload"] != "L"]
    long = [p for p in matched["exposure"] if p[0]["workload"] == "L"]
    require(len(code) == 6 and len(set(a["workload"] for a, _ in code)) == 6,
            "not six distinct code pairs")
    report = {
        "matched": {name: len(v) for name, v in matched.items()},
        "code": summarize(code),
        "first_code_in_process": summarize([p for p in code if p[0]["trial"] == 0]),
        "long": summarize(long),
        "long_pair_wall": summarize([p for p in long if p[0]["index"] == 2]),
        "per_case": [],
    }
    for idx, cache in sorted({(a["index"], a["cached_tokens"]) for a, _ in long}):
        report[f"long_{idx}_{cache}"] = summarize(
            [p for p in long if (p[0]["index"], p[0]["cached_tokens"]) == (idx, cache)])
    for name in ("A256", "A1536"):
        report[name] = summarize([p for p in matched["append"] if p[0]["workload"] == name])
    for a, b in code + matched["append"]:
        rate = row_metrics(b)["tokens_s"]
        report["per_case"].append({
            "name": a["workload"], "group": a["mode"][0], "input": a["prompt_tokens"],
            "output": a["completion_tokens"], "cached": a["cached_tokens"],
            "base": row_metrics(a), "trial": row_metrics(b),
            "cycles": b["completion_tokens"] - 1 - b["accepted"],
            "remaining_decode_time_cut_pct_to_31": 100 * max(0, 1 - rate/31),
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    try:
        print(json.dumps(trial(args.data), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise SystemExit(f"comparison failed: {exc}") from exc


if __name__ == "__main__":
    main()
