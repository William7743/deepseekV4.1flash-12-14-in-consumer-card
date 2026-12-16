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


class ReadCounter:
    """Follow a Linux server across a run, failing if its PID was reused."""

    def __init__(self, pid):
        if pid is not None and (type(pid) is not int or pid <= 0):
            raise ValueError("The optional llama-server PID must be positive")
        self.root = Path(f"/proc/{pid}") if pid else None
        self.started = self.identity() if pid else None
        self.previous = 0

    def identity(self):
        # Field 22 after the parenthesized task name.
        return int((self.root / "stat").read_text().rsplit(")", 1)[1].split()[19])

    def __call__(self):
        if self.root is None:
            return 0
        fields = dict(
            pair.split(":", 1) for pair in (self.root / "io").read_text().splitlines()
        )
        current = int(fields["read_bytes"])
        if self.identity() != self.started or current < self.previous:
            raise ValueError("Server process or storage counter changed during the run")
        self.previous = current
        return current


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
        if obj.get("usage") is not None:
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        for choice in obj.get("choices", []):
            value = choice.get("delta", {}).get("content")
            if value:
                stamps.append(clock())
                parts.append(value)
    if not done or not isinstance(usage, dict) or len(stamps) < 2:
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
    required = ("completion_tokens", "prompt_tokens")
    if any(k not in usage for k in required):
        raise ValueError("Usage is missing required token counts")
    tokens = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if tokens != prompt["max_tokens"] or usage["prompt_tokens"] != 34 or cached != 0:
        raise ValueError(f"Length or prompt reuse changed: {usage}")
    if (
        not all(math.isfinite(x) for x in stamps)
        or stamps[0] <= start
        or stamps[-1] <= stamps[0]
    ):
        raise ValueError("Invalid or zero elapsed time")
    if not isinstance(tokens, int) or not isinstance(usage["prompt_tokens"], int):
        raise ValueError("Invalid usage counts")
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


def report_groups(rows):
    groups = [("all", rows)]
    if len(rows) > 4:
        groups.append(("last four", rows[-4:]))
    return groups


def summarize(rows):
    gaps = sorted(x for row in rows for x in row["gaps_ms"])
    p95 = gaps[math.ceil(0.95 * len(gaps)) - 1]
    return statistics.median(r["mean_client_itl_ms"] for r in rows), p95


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--server-pid",
        type=int,
        help="Optional local Linux server PID for process read counters",
    )
    args = parser.parse_args()
    reads = ReadCounter(args.server_pid)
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
                    before = reads()
                    row = dict(
                        task=task,
                        block=rnd,
                        idx=len(rows) + 1,
                        **run(client, prompts[task]),
                    )
                    if args.server_pid:
                        row["read_total_bytes"] = reads() - before
                    rows.append(row)
                    print(json.dumps(row), file=f, flush=True)
                    print(
                        f"{rnd + 1} {task}  {row['mean_client_itl_ms']:.2f} ms  "
                        f"{row['tokens_per_s']:.2f} tok/s  {row['output_sha256'][:12]}",
                        flush=True,
                    )
    finally:
        client.close()
    for title, subset in report_groups(rows):
        median_itl, p95_gap = summarize(subset)
        print(
            f"{title}  median request ITL {median_itl:.2f} ms  "
            f"pooled P95 gap {p95_gap:.2f} ms  "
            f"median decode {statistics.median(r['tokens_per_s'] for r in subset):.2f} tok/s"
        )


if __name__ == "__main__":
    main()
