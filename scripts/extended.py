"""Record a longer held-out coding response against a local single-slot server."""

from pathlib import Path
import argparse
import hashlib
import http.client
import json
import math
import statistics
import time
import bench


PROMPT = (
    "Write a Python function that merges overlapping time intervals, with type hints. "
    "Include tests for empty input, unsorted intervals, duplicates and adjacent intervals. "
    "Explain the complexity and how the function treats interval boundaries. "
    "Use English only. Start with the Python code."
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--server-pid", type=int)
    args = p.parse_args()
    if not 1 <= args.rounds <= 12:
        p.error("Select between 1 and 12 repetitions")
    body = dict(
        model="DeepSeek-V4.1-Flash-1214-Q2_K_S",
        temperature=0.0,
        seed=42,
        max_tokens=128,
        stream=True,
        stream_options={"include_usage": True},
        cache_prompt=False,
        messages=[{"role": "user", "content": PROMPT}],
    )

    reads = bench.ReadCounter(args.server_pid)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    result = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.out.open("x", encoding="utf8") as f:
            for index in range(1, args.rounds + 1):
                start_bytes = reads()
                start = time.perf_counter()
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    data,
                    {"Content-Type": "application/json"},
                )
                response = client.getresponse()
                if response.status != 200:
                    raise RuntimeError(response.status)
                first_bytes = []

                def clock():
                    timestamp = time.perf_counter()
                    if not first_bytes:
                        first_bytes.append(reads())
                    return timestamp

                stamps, reply, usage, counters = bench.stream(response, clock)
                response.read()
                nt = usage["completion_tokens"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if (
                    usage["prompt_tokens"] != 55
                    or len(stamps) != nt
                    or nt != 128
                    or cached != 0
                ):
                    raise ValueError((nt, len(stamps), cached))
                diff = stamps[-1] - stamps[0]
                if diff <= 0 or not math.isfinite(diff):
                    raise ValueError("Invalid response timing")
                rec = dict(
                    idx=index,
                    task="intervals",
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=nt,
                    cached_tokens=cached,
                    read_prefill_bytes=first_bytes[0] - start_bytes
                    if args.server_pid
                    else None,
                    read_decode_bytes=reads() - first_bytes[0]
                    if args.server_pid
                    else None,
                    draft_tokens=counters.get("draft_n"),
                    accepted=counters.get("draft_n_accepted"),
                    input_sha256=hashlib.sha256(data).hexdigest(),
                    output_sha256=hashlib.sha256(reply.encode()).hexdigest(),
                    timestamps_relative_s=[t - start for t in stamps],
                )
                result.append(rec)
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                f.flush()
                print(
                    index,
                    usage["prompt_tokens"],
                    nt,
                    round(diff * 1000 / 127, 2),
                    round(127 / diff, 2),
                    rec["read_decode_bytes"],
                    rec["output_sha256"][:12],
                    flush=True,
                )
    finally:
        client.close()
    print("Distinct answers", len(set(s["output_sha256"] for s in result)))
    print(
        "Median ITL ms",
        statistics.median(
            1000
            * (r["timestamps_relative_s"][-1] - r["timestamps_relative_s"][0])
            / 127
            for r in result
        ),
    )


if __name__ == "__main__":
    main()
