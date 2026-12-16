"""Validate held-out completions, the placement sweep and paired AIPerf captures."""

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from recheck import expected_hashes, finite_number, load_jsonl, summary, validate

DATA = Path(__file__).resolve().parents[1] / "measurements" / "tensor"
SCHEDULE = [(67, 0), (67, 1), (78, 1), (78, 0), (100, 0), (56, 0), (56, 1)]
INPUT = "385a07c45b83c0e29bce9fcd29461eaf19a76e9b8ec71d778794ef35e6f56c5e"
ANSWER = "446102c2686da23d85106b8e3f99010c17a242c95c981835514cbf3b2841d30a"


def require(cond, message):
    if not cond:
        raise ValueError(message)


def is_hash(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s) is not None


def extended(rows, *, require_match=True):
    """Do not let outliers or rejected answers disappear from the denominator."""
    require(len(rows) == 3, "Expected three interval replies")
    intervals, times, reads, firsts = [], [], [], []
    matched = 0
    for i, r in enumerate(rows, 1):
        require(r["task"] == "intervals" and r["idx"] == i, "Unexpected request")
        require(
            (r["prompt_tokens"], r["completion_tokens"], r["cached_tokens"])
            == (55, 128, 0),
            "Token count or cache changed",
        )
        require(
            r["input_sha256"] == INPUT and is_hash(r["output_sha256"]),
            "Invalid prompt or answer digest",
        )
        matched += int(r["output_sha256"] == ANSWER)
        require(0 <= r["accepted"] <= r["draft_tokens"], "Invalid draft counts")
        t = r["timestamps_relative_s"]
        require(
            len(t) == 128 and all(finite_number(v) and v >= 0 for v in t),
            "Invalid timestamps",
        )
        gaps = [b - a for a, b in zip(t, t[1:])]
        require(
            min(gaps) >= 0 and t[-1] > t[0],
            "Recording clock moved backwards or stopped",
        )
        require(
            all(
                type(r[k]) is int and r[k] >= 0
                for k in ("read_prefill_bytes", "read_decode_bytes")
            ),
            "Missing process counters",
        )
        intervals.extend(gaps)
        times.append((t[-1] - t[0]) * 1000 / 127)
        firsts.append(t[0])
        reads.append(r["read_decode_bytes"] / 1e9)
    require(not require_match or matched == 3, "Output changed")
    return dict(
        matched=matched,
        ttft_s=firsts,
        itl_ms=times,
        median_ms=median(times),
        p95_ms=sorted(intervals)[math.ceil(0.95 * len(intervals)) - 1] * 1000,
        decode_gb=reads,
    )


def validate_replay(p, require_match=True):
    """Check the three actual request identities and both individual latency pairs."""
    reference = p["reference"]
    candidate = p["candidate"]
    a, b = reference["samples"], candidate["samples"]
    require(len(a) == len(b) == 3, "Replay length")
    matches = []
    identities = set()
    for i, (x, y) in enumerate(zip(a, b)):
        key = (
            "phase",
            "trace",
            "index",
            "payload_sha256",
            "usage_prompt_tokens",
            "usage_completion_tokens",
            "usage_prompt_cache_read_tokens",
        )
        require(all(x[k] == y[k] for k in key), f"Different request at {i}")
        require(
            is_hash(x["payload_sha256"])
            and is_hash(x["text_sha256"])
            and is_hash(y["text_sha256"]),
            "Invalid capture digest",
        )
        require(x["phase"] == ("warmup" if i == 0 else "profiling"), "Unexpected phase")
        require(
            tuple(x[k] for k in key[-3:])
            == [(462, 1, 0), (399, 25, 1), (399, 24, 395)][i],
            "Usage mismatch",
        )
        matches.append(x["text_sha256"] == y["text_sha256"])
        identities.add(tuple(x[k] for k in key[:3]))
    require(len(identities) == 3, "Duplicate trace or request")
    require(p["all_text_hashes_equal"] is all(matches), "Invalid match flag")
    require(not require_match or all(matches), "Text changed")
    for block in (reference, candidate):
        s = block["summary"]
        require(
            s["completed_request_count"] == 2 and s["request_error_rate"] == 0,
            "Incomplete replay",
        )
        recs = block["samples"][1:]
        for name in ("time_to_first_token", "inter_token_latency", "request_latency"):
            require(
                all(finite_number(t[name]) and t[name] > 0 for t in recs),
                "Invalid latency",
            )
            require(
                math.isclose(s[name], mean(t[name] for t in recs), abs_tol=0.001),
                "Inconsistent AIPerf mean",
            )
        for r in recs:
            measured = (r["request_latency"] - r["time_to_first_token"]) / (
                r["usage_completion_tokens"] - 1
            )
            require(
                math.isclose(measured, r["inter_token_latency"], abs_tol=0.001),
                "Inconsistent per-request ITL",
            )
        require(
            s["observation_duration_s"] > 0 and s["benchmark_duration"] > 0,
            "Invalid timing",
        )
        rate = (
            sum(r["usage_completion_tokens"] for r in recs)
            / s["observation_duration_s"]
        )
        require(
            math.isclose(rate, s["output_token_throughput"], rel_tol=1e-7),
            "Unexpected wall-clock throughput",
        )
    return matches


def schedule(rows):
    expected = [(67, 0)] * 3 + SCHEDULE + SCHEDULE[::-1]
    require(len(rows) == len(expected) * 2, "Placement schedule length")
    normalized = validate(rows, "placement sweep", expected_hashes())
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        key = (r["cap"], r["multi"])
        require(key == expected[i // 2], "Unbalanced or reordered schedule")
        if i >= 6:
            require(
                r["read_total_bytes"] == 0, "Scored placement sweep had storage reads"
            )
            groups[key].append(normalized[i])
    return {k: summary(v) for k, v in groups.items()}


def process_reads(rows, completed):
    expected = {("final", "reference"), ("reverse", "reference")}
    expected.update((k, "candidate") for k in completed if k != "reverse")
    result = {}
    for r in rows:
        key = (r["capture"], r["side"])
        require(key in expected and key not in result, "Unknown or repeated server run")
        require(
            int(r["client_exit"]) == int(r["server_exit"]) == 0, "Unclean process exit"
        )
        first = int(r["read_before_bytes"])
        last = int(r["read_after_bytes"])
        require(0 <= first <= last, "Invalid process counters")
        result[key] = last - first
    require(set(result) == expected, "Missing capture in storage records")
    return result


def mixed():
    meta = json.loads((DATA / "mix-meta.json").read_text())
    require(
        len(meta) == 2
        and meta[0]["routes_sha256"] == meta[1]["routes_sha256"]
        and is_hash(meta[0]["routes_sha256"]),
        "Changed routed execution",
    )
    outputs = []
    hashes = expected_hashes()
    for i, m in enumerate(meta):
        require(
            m["records"] == 11920
            and m["client_exit"] == m["server_exit"] == 0
            and m["adaptive"] is bool(i),
            "Invalid mixed test",
        )
        require(m["replacements"] == [0, 819][i], "Unexpected eviction count")
        base = DATA / f"mix{i}-before.jsonl"
        raw = load_jsonl(base)
        require(len(raw) == 6, "Need six starting requests")
        before = validate(raw, str(base), hashes)
        code = extended(load_jsonl(DATA / f"mix{i}-coding.jsonl"))
        after = load_jsonl(DATA / f"mix{i}-after.jsonl")
        require(len(after) == 2, "Need two return requests")
        # Normalize indices after the coding phase. Keep each sample once.
        require([r["idx"] for r in after] == [1, 2], "Incorrect return order")
        together = validate(
            raw + [dict(r, idx=n) for n, r in enumerate(after, 7)], str(base), hashes
        )
        outputs.append(
            dict(before=summary(before), coding=code, after=summary(together[-2:]))
        )
    return outputs


def engram():
    """Six settling requests, followed by two mirrored AB/BA blocks."""
    rows = load_jsonl(DATA / "engtest.jsonl")
    norm = validate(rows, "engram", expected_hashes())
    expected = [0, 80, 0, 0, 80, 80, 0, 80, 0, 0, 80]
    require(len(norm) == 2 * len(expected), "Unexpected engram schedule")
    groups = {0: [], 80: []}
    for i, (raw, r) in enumerate(zip(rows, norm)):
        k = raw["engram_gpu_pct"]
        require(k == expected[i // 2], "Changed placement")
        if i >= 6:
            require(raw["read_total_bytes"] == 0, "An engram comparison hit disk")
            groups[k].append(r)
    return {k: summary(v) for k, v in groups.items()}


def numerical():
    """Check both non-overlapping test suites in the extended kernel log."""
    source = (DATA / "engram-numeric.txt").read_text(encoding="utf8")
    exact = [
        (int(i), int(n)) for i, n in re.findall(r"mismatch[ =](\d+)/(\d+)", source)
    ]
    approx = [float(x) for x in re.findall(r"err=([0-9.eE+\-]+)", source)]
    require(
        len(exact) == 75 and all(i == 0 and n > 0 for i, n in exact),
        "Missing or failed exact checks",
    )
    require(
        len(approx) == 36 and max(approx) < 0.0002, "Missing or failed scalar checks"
    )
    return len(exact), sum(n for _, n in exact), max(approx)


def main():
    print(
        "55 input / 128 output, median of three requests. Storage reads cover decode only."
    )
    for name in (
        "longbase",
        "longtc",
        "longcompat",
        "pagerext",
        "longexclusive",
        "longmany",
        "rc-long",
        "fan-long",
        "rc-reverse",
        "eg-long",
    ):
        rejected = name == "longtc"
        s = extended(load_jsonl(DATA / f"{name}.jsonl"), require_match=not rejected)
        require(not rejected or s["matched"] < 3, "Unexpected status for rejected run")
        print(
            name,
            f"match {s['matched']}/3",
            "ITL ms",
            [round(v, 2) for v in s["itl_ms"]],
            "median",
            round(s["median_ms"], 2),
            "P95",
            round(s["p95_ms"], 2),
            "GB",
            [round(v, 2) for v in s["decode_gb"]],
        )
    print("AIPerf AgentX, matched request identities and reported text matches")
    completed = {}
    final = json.loads((DATA / "agentx-final.json").read_text(encoding="utf8"))
    for f in sorted(DATA.glob("agentx-*.json")):
        p = json.loads(f.read_text(encoding="utf8"))
        matches = validate_replay(
            p, require_match=f.stem not in {"agentx-cpu-order", "agentx-many"}
        )
        if f.stem == "agentx-reverse":
            require(
                p["candidate"] == final["candidate"],
                "The optimized capture changed in the reverse check",
            )
        else:
            require(
                p["reference"] == final["reference"], "Control changed across replays"
            )
        if f.stem in {"agentx-cpu-order", "agentx-many"}:
            require(
                matches == [True, False, False],
                "Unexpected status of the negative control",
            )
        a, b = p["reference"]["summary"], p["candidate"]["summary"]
        completed[f.stem.removeprefix("agentx-")] = p
        print(
            f.stem,
            "matched",
            matches,
            "ITL ms",
            round(a["inter_token_latency"], 2),
            "->",
            round(b["inter_token_latency"], 2),
            "TTFT s",
            round(b["time_to_first_token"] / 1000, 3),
            "duration s",
            round(b["benchmark_duration"], 3),
        )
    with (DATA / "agentx-process.csv").open(encoding="utf8", newline="") as stream:
        records = list(csv.DictReader(stream))
    read_totals = process_reads(records, completed)
    for name, k in read_totals.items():
        print(f"{name} reads including warm-up {k / 1e9:.3f} GB")
    print("Exact cases, values, max scalar error", *numerical())
    for cap, v in engram().items():
        print(
            "Engram split",
            cap,
            "ITL ms",
            round(1000 * v["median_request_itl_s"], 2),
            "median tok/s",
            round(v["median_decode_tokens_per_s"], 2),
        )
    for title, c in zip(["fixed", "adaptive"], mixed()):
        print(
            title,
            "coding ITL and return ITL (ms)",
            round(c["coding"]["median_ms"], 2),
            round(1000 * c["after"]["median_request_itl_s"], 2),
        )
    print("In-process comparison after six settling requests")
    for (cap, multi), s in schedule(load_jsonl(DATA / "tune.jsonl")).items():
        print(
            f"GPU {cap:3}% CPU group {multi} ITL {1000 * s['median_request_itl_s']:.2f} ms  P95 {1000 * s['pooled_interval_p95_s']:.2f} ms  {s['median_decode_tokens_per_s']:.2f} tok/s"
        )


if __name__ == "__main__":
    main()
