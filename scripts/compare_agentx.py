"""Check two local AIPerf 0.15.0 AgentX exports without printing their prompts."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import statistics
from pathlib import Path


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def records(file):
    rows = {}
    with file.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            m = r["metadata"]
            key = (m["benchmark_phase"], m["source_trace_id"], m["source_outer_idx"])
            if key in rows:
                raise ValueError(f"Duplicate phase/trace/index in {file.name}")
            rows[key] = r
    return rows


def check_response(raw, inputs, outputs):
    if raw["status"] != 200 or raw["metadata"].get("was_cancelled"):
        raise ValueError("HTTP failure or cancelled request")
    if raw["payload"].get("max_completion_tokens") != outputs:
        raise ValueError("Server output length differs from the requested length")
    parts, usage, done = [], None, False
    for event in raw["responses"]:
        for packet in event["packets"]:
            if packet["name"] != "data":
                continue
            if packet["value"].strip() == "[DONE]":
                done = True
                continue
            body = json.loads(packet["value"])
            if body.get("usage"):
                usage = body["usage"]
            for choice in body.get("choices", []):
                delta = choice.get("delta") or {}
                parts.append(delta.get("content") or "")
    if not done or not usage:
        raise ValueError("Missing final response or usage")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (inputs, outputs):
        raise ValueError("SSE usage disagrees with the metrics export")
    return hashlib.sha256("".join(parts).encode("utf8")).hexdigest()


def extract(directory):
    summary = json.loads(
        (directory / "profile_export_aiperf.json").read_text(encoding="utf8")
    )
    if summary["was_cancelled"] or summary["error_summary"]:
        raise ValueError("Incomplete AIPerf run")
    raw = records(directory / "profile_export_raw.jsonl")
    data = records(directory / "profile_export.jsonl")
    if data.keys() != raw.keys() or len(data) != 3:
        raise ValueError("Expected three corresponding raw and metric records")
    samples = []
    for key in sorted(data, key=lambda k: (k[0] != "warmup", k[1], k[2])):
        phase, trace, index = key
        m = data[key]["metrics"]
        sample = dict(
            phase=phase,
            trace=trace,
            index=index,
            payload_sha256=digest(raw[key]["payload"]),
        )
        for field in (
            "usage_prompt_tokens",
            "usage_completion_tokens",
            "usage_prompt_cache_read_tokens",
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
        ):
            sample[field] = m.get(field, {}).get("value")
        sample["text_sha256"] = check_response(
            raw[key], sample["usage_prompt_tokens"], sample["usage_completion_tokens"]
        )
        samples.append(sample)
    measured = [r for r in samples if r["phase"] == "profiling"]
    if len(measured) != 2 or samples[0]["phase"] != "warmup":
        raise ValueError("Expected a warm-up and two measured requests")
    results = {
        k: summary[k]["avg"]
        for k in (
            "completed_request_count",
            "request_error_rate",
            "benchmark_duration",
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
            "output_token_throughput",
            "overall_usage_prompt_cache_read_pct",
        )
    }
    if results["completed_request_count"] != 2 or results["request_error_rate"] != 0:
        raise ValueError("Expected two completed requests with no errors")
    for field in ("time_to_first_token", "inter_token_latency", "request_latency"):
        if not math.isclose(
            results[field], statistics.mean(r[field] for r in measured), abs_tol=1e-5
        ):
            raise ValueError(f"Aggregate mismatch for {field}")
    seconds = results["benchmark_duration"]
    # AIPerf can use the whole analyzer window for the throughput metric.
    # The first submitted request and last response span a slightly shorter time.
    if "start_time" in summary and "end_time" in summary:
        seconds = (
            datetime.fromisoformat(summary["end_time"])
            - datetime.fromisoformat(summary["start_time"])
        ).total_seconds()
        if seconds <= 0:
            raise ValueError("Invalid AIPerf observation window")
        results["observation_duration_s"] = seconds
    rate = sum(r["usage_completion_tokens"] for r in measured) / seconds
    if not math.isclose(results["output_token_throughput"], rate, rel_tol=0.001):
        raise ValueError("Aggregate output rate disagrees with measured usage")
    return dict(samples=samples, summary=results)


def compare(reference, candidate):
    if len(reference["samples"]) != len(candidate["samples"]):
        raise ValueError("Different numbers of records")
    for left, right in zip(reference["samples"], candidate["samples"]):
        for field in (
            "phase",
            "trace",
            "index",
            "payload_sha256",
            "usage_prompt_tokens",
            "usage_completion_tokens",
        ):
            if left[field] != right[field]:
                raise ValueError(
                    f"Unmatched {field} at {left['phase']} index {left['index']}"
                )
    return {
        "reference": reference,
        "candidate": candidate,
        "all_text_hashes_equal": all(
            before["text_sha256"] == after["text_sha256"]
            for before, after in zip(reference["samples"], candidate["samples"])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(extract(args.reference), extract(args.candidate))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
