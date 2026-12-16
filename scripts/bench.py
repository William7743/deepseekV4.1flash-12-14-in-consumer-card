#!/usr/bin/env python3
"""Sequential, loopback-only streaming timing probe. Python 3.9+."""

import argparse
import hashlib
import http.client
import json
import math
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stream(response, clock=time.perf_counter):
    stamps, parts = [], []
    usage = timings = None
    done = False
    for line in response:
        if not line.startswith(b"data:"):
            continue
        msg = line[5:].strip()
        if msg == b"[DONE]":
            done = True
            break
        obj = json.loads(msg)
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        for choice in obj.get("choices", []):
            value = choice.get("delta", {}).get("content")
            if value:
                stamps.append(clock())
                parts.append(value)
    if not done or not usage or len(stamps) < 2:
        raise ValueError(
            "Incomplete stream, missing usage, or fewer than two text events"
        )
    return stamps, "".join(parts), usage, timings or {}


def run(client, prompt):
    start = time.perf_counter()
    client.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(prompt),
        {"Content-Type": "application/json"},
    )
    response = client.getresponse()
    if response.status != 200:
        raise RuntimeError(f"Server returned HTTP {response.status}")
    stamps, text, usage, timings = stream(response)
    response.read()
    gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    tokens = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if tokens != prompt["max_tokens"] or usage["prompt_tokens"] != 34 or cached != 0:
        raise ValueError(f"Length or prompt reuse changed: {usage}")
    if len(stamps) != tokens:
        raise ValueError(
            "Text events and token counts differ. Report chunk gaps separately."
        )
    if not all(math.isfinite(gap) and gap >= 0 for gap in gaps):
        raise ValueError("Invalid clock readings")
    return dict(
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=tokens,
        cached_tokens=cached,
        ttft_s=stamps[0] - start,
        gaps_ms=gaps,
        timestamps_relative_s=[stamp - start for stamp in stamps],
        mean_client_itl_ms=statistics.mean(gaps),
        tokens_per_s=(tokens - 1) / (stamps[-1] - stamps[0]),
        output_sha256=hashlib.sha256(text.encode()).hexdigest(),
        draft_tokens=timings.get("draft_n", 0),
        accepted=timings.get("draft_n_accepted", 0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use at least one round")
    prompts = {}
    for task in "XY":
        d = json.loads(
            (ROOT / "analysis" / f"prompt-{task}.json").read_text(encoding="utf8")
        )
        d.update(
            max_tokens=32,
            cache_prompt=False,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        prompts[task] = d
    args.out.parent.mkdir(parents=True, exist_ok=True)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    rows = []
    try:
        with args.out.open("x", encoding="utf8") as f:
            for rnd in range(args.rounds):
                for task in "XY":
                    row = dict(
                        task=task,
                        block=rnd,
                        idx=len(rows) + 1,
                        **run(client, prompts[task]),
                    )
                    rows.append(row)
                    print(json.dumps(row), file=f, flush=True)
                    print(
                        f"{rnd + 1} {task}  {row['mean_client_itl_ms']:.2f} ms  "
                        f"{row['tokens_per_s']:.2f} tok/s  {row['output_sha256'][:12]}",
                        flush=True,
                    )
    finally:
        client.close()
    for title, subset in [("all", rows), ("last four", rows[-4:])]:
        gaps = sorted(x for row in subset for x in row["gaps_ms"])
        print(
            f"{title}  median request ITL {statistics.median(r['mean_client_itl_ms'] for r in subset):.2f} ms  "
            f"pooled P95 gap {gaps[math.ceil(0.95 * len(gaps)) - 1]:.2f} ms"
        )


if __name__ == "__main__":
    main()
