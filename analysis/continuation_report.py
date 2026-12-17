"""Check matched single-user measurements. Use only public, text-free files."""
from pathlib import Path
import argparse
import csv
import json
import math
import statistics as stats

from continuation_pairs import MATCH_FIELDS, metrics, read_jsonl, summarize_pairs, validate_row

DATA = Path(__file__).resolve().parents[1] / "measurements" / "continuation"


def check_long(rows, cached=132159, pairs=4):
    """Verify both continuations. Each adjacent pair uses a single idle server."""
    rows = list(rows)
    if len(rows) != pairs * 4:
        raise ValueError("wrong number of measurements")
    keys = set()
    for r in rows:
        validate_row(r)
        if (r["index"] not in (1, 2) or r["mode"] not in ("0", "127")
                or r["prompt_tokens"] != 132227 or r["cached_tokens"] != cached
                or r["completion_tokens"] != {1: 63, 2: 44}[r["index"]]):
            raise ValueError("continuation workload changed")
        keys.add((r["trial"], r["index"]))
    if keys != {(t, i) for t in range(2 * pairs) for i in (1, 2)}:
        raise ValueError("missing or duplicated record")
    groups = summarize_pairs(rows)["groups"]
    if len(groups) != 2 or any(g["retained_pairs"] != pairs for g in groups):
        raise ValueError("unequal responses, token counts, speculative counters or process reads")
    for i, group in enumerate(groups, start=1):
        series = sorted((r for r in rows if r["index"] == i), key=lambda r: r["trial"])
        deltas = []
        for a, b in zip(series[::2], series[1::2]):
            base, trial = (a, b) if a["mode"] == "0" else (b, a)
            deltas.append(itl_ms(trial) - itl_ms(base))
        group["itl_changes_ms"] = deltas
    return groups


def itl_ms(row):
    ns = row["content_ns"]
    return (ns[-1] - ns[0]) / (1e6 * (row["completion_tokens"] - 1))


def check_live(rows, reference):
    """Check every served reply before computing first, complete and warm windows."""
    refs = {r["index"]: r for r in reference if r["mode"] == "0"}
    rows = list(rows)
    if [(r["trial"], r["index"]) for r in rows] != [(t, i) for t in range(5) for i in (1, 2)]:
        raise ValueError("expected five consecutive pairs of live replies")
    for r in rows:
        validate_row(r)
        ref = refs[r["index"]]
        if r["mode"] != "static" or any(r[k] != ref[k] for k in MATCH_FIELDS):
            raise ValueError("live request, response or counters changed")
        if r["trial"] >= 2 and r["read_bytes"]:
            raise ValueError("storage reads in warm verification window")
    result = {}
    for i in (1, 2):
        group = [r for r in rows if r["index"] == i]
        result[str(i)] = {"first": metrics(group[:1]), "all": metrics(group), "warm": metrics(group[2:])}
    return result


def check_widths(rows, order, indices):
    """Draft counters may change when the proposal limit changes."""
    rows = list(rows)
    if [(int(r["mode"]), r["trial"], r["index"]) for r in rows] != [
        (m, t, i) for t, m in enumerate(order) for i in indices
    ]:
        raise ValueError("incomplete proposal sweep")
    reference = {}
    for r in rows:
        validate_row(r)
        ref = reference.setdefault(r["index"], r)
        if any(r[k] != ref[k] for k in MATCH_FIELDS if k not in ("draft_tokens", "accepted")):
            raise ValueError("changed prompt, cache, text or output length in proposal sweep")
    return {str(i): {str(m): metrics([r for r in rows if r["index"] == i and int(r["mode"]) == m])
                     for m in sorted(set(order))} for i in indices}


def check_aiperf(rows):
    """Use exported run means, independent of the HTTP gap estimator."""
    rows = list(rows)
    fields = ("time_to_first_token", "inter_token_latency", "request_latency",
              "output_token_throughput")
    if [str(r["mode"]) for r in rows] != ["127", "0", "0", "127", "0", "127", "127", "0"]:
        raise ValueError("unexpected native replay order")
    if [r["trial"] for r in rows] != list(range(rows[0]["trial"], rows[0]["trial"] + 8)):
        raise ValueError("nonconsecutive AIPerf runs")
    matched = None
    for r in rows:
        s = r["summary"]
        if (s["completed_request_count"] != 2 or s["request_error_rate"] != 0
                or type(r["read_bytes"]) is not int or r["read_bytes"] < 0):
            raise ValueError("unexpected completion, error rate or storage reads")
        samples = r["samples"]
        layout = [(x["phase"], x["usage_prompt_tokens"], x["usage_completion_tokens"],
                   x["usage_prompt_cache_read_tokens"]) for x in samples]
        if layout != [("warmup", 462, 1, 458), ("profiling", 399, 25, 395), ("profiling", 399, 24, 395)]:
            raise ValueError("unexpected native replay lengths or reuse")
        hashes = [(x["payload_sha256"], x["text_sha256"]) for x in samples]
        if matched is None:
            matched = hashes
        if matched != hashes:
            raise ValueError("different native replay input or output")
        for field in fields[:3]:
            avg = stats.mean(x[field] for x in samples[1:])
            if not math.isclose(s[field], avg, abs_tol=1e-5):
                raise ValueError("inconsistent AIPerf run mean")
    def medians(group):
        return {m: {field: stats.median(r["summary"][field] for r in group if str(r["mode"]) == m)
                    for field in fields} for m in ("0", "127")}

    clean = []
    for a, b in zip(rows[::2], rows[1::2]):
        if a["read_bytes"] == 0 and b["read_bytes"] == 0:
            clean.extend([a, b])
    return {"retained_pairs": len(clean) // 2, "all": medians(rows),
            "paired_zero_read": medians(clean) if clean else None}


def audit_operators(directory):
    selected = {}
    for name in ("sparse", "looped", "unrolled"):
        with (directory / (name + ".csv")).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["graph"] != "main" or r["positions"] not in ("3", "64"):
                    continue
                if r["operation"] not in ("(subtotal)", "FLASH_ATTN_EXT", "LIGHTNING_INDEXER",
                                          "ffn_gate_exps", "ffn_down_exps", "attn_output_a"):
                    continue
                if r["frames"] != ("52" if r["positions"] == "3" else "2"):
                    raise ValueError("unexpected number of sampled graphs")
                selected[f"{name}/{r['mode']}/{r['positions']}/{r['operation']}"] = float(r["average_ms"])
    return selected


def compare_historical(rows, archived):
    corpus = list(archived)
    results = []
    for r in rows:
        expected = [x for x in corpus if x["output_sha256"] == r["text_sha256"]
                    and all(r[key] == x[key] for key in ("draft_tokens", "accepted", "prompt_tokens",
                                                          "completion_tokens", "cached_tokens"))
                    and x.get("input_sha256", r["payload_sha256"]) == r["payload_sha256"]]
        results.append(bool(expected))
    return {"matched": sum(results), "total": len(results)}


def report(d=DATA):
    reference = d.parent / "decode" / "cert1"
    out = {
        "wide_release": check_long(read_jsonl(d / "release/release.jsonl")),
        "wide_diagnostic": check_long(read_jsonl(d / "diagnostic/control.jsonl")),
        "guarded": check_long(read_jsonl(d / "guarded/long.jsonl"), pairs=2),
        "historical_checks": {},
        "operator_ms": audit_operators(d / "operators"),
        "live": check_live(read_jsonl(d / "live/confirm.jsonl"), read_jsonl(d / "guarded/long.jsonl")),
    }
    for name in ("long", "coding", "xy"):
        order = [2, 3, 4, 4, 3, 2] if name == "xy" else [2, 3, 4, 5, 5, 4, 3, 2]
        indices = (1,) if name == "coding" else (1, 2)
        out["width_" + name] = check_widths(read_jsonl(d / "widths" / (name + ".jsonl")), order, indices)
    for label in ("diagnostic", "guarded"):
        for name, history in (("xy", "short"), ("coding", "code")):
            rows = list(read_jsonl(d / label / (name + ".jsonl")))
            out[label + "_" + name] = summarize_pairs(rows)["groups"]
            out["historical_checks"][label + "_" + name] = compare_historical(
                rows, read_jsonl(reference / (history + ".jsonl")))
    for level in (128, 2048, 8192):
        rows = list(read_jsonl(d / "diagnostic" / f"prefix-{level}.jsonl"))
        out[f"prefix_{level}"] = summarize_pairs(rows)["groups"]
    out["return_after_switch"] = summarize_pairs(read_jsonl(d / "guarded/confirm.jsonl"))["groups"]
    for label in ("wide", "guarded"):
        out["native_" + label] = check_aiperf(read_jsonl(d / "agentx" / (label + ".jsonl")))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = report(args.data)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("workload                 request pairs    ITL (ms)         decode (tok/s)   TTFT (s)     TTOT (s)")
    for name, val in result.items():
        if not isinstance(val, list):
            continue
        for group in val:
            a, b = group["control"], group["candidate"]
            fields = ("median_itl_ms", "median_decode_tokens_s", "median_ttft_s", "median_ttot_s")
            numbers = "  ".join(f"{a[k]:.2f} -> {b[k]:.2f}" if a[k] is not None else "no pairs" for k in fields)
            print(f"{name:25} {group['index']} {group['retained_pairs']:5}   {numbers}")
    for k in ("native_wide", "native_guarded"):
        group = result[k]
        print(k, "independent AIPerf runs, pairs with zero reads", group["retained_pairs"])
        for subset in ("all", "paired_zero_read"):
            if group[subset]:
                print(subset, "ITL", " -> ".join(f"{v['inter_token_latency']:.3f}"
                                                   for v in group[subset].values()), "ms")
    for index, data in result["live"].items():
        print("Live reply", index, "first and warm tokens/s",
              *(round(data[phase]["median_decode_tokens_s"], 3) for phase in ("first", "warm")))
    print("Archived hash, usage and draft checks", result["historical_checks"])


if __name__ == "__main__":
    main()
