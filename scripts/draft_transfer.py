"""Measure fixed proposal limits on new prompts, recording only counts and digests."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time

import bench


PROMPTS = {
    "lru": "Write a Python class for an LRU cache with a maximum entry count. Implement get and put, evict the least recently used entry, and provide a short example. Use English. Start with the class definition.",
    "sql": "A table orders has columns customer_id, order_id, placed_at and amount. In PostgreSQL return the two highest value orders per customer this month, breaking ties by order_id. Show the SQL first, then explain the window and date bounds in English.",
    "explain": "In plain English, explain why automatic retries can make a busy web service slower. Give an example with two clients, then describe how jitter and a retry limit help. Avoid code.",
    "chinese": "请用中文向初学者解释数据库索引为什么能加快查询，为什么会拖慢写入。用一个订单查询的例子，分三段说明，最后给出选择索引的建议。",
    "tests": "Implement binary search over a sorted list of integers in TypeScript. Return the first matching index, or minus one. Include tests for duplicates, absent keys and the empty list. Use English and give the code first.",
}
# Preload both endpoints, then reverse the order of each block.
ORDER = (2, 4, 3, 2, 3, 4, 4, 3, 2)


def body(name):
    return json.dumps(dict(model="DeepSeek-V4.1-Flash-1214-Q2_K_S",
                           messages=[{"role": "user", "content": PROMPTS[name]}],
                           temperature=0, seed=42, max_tokens=128, stream=True,
                           stream_options={"include_usage": True}, cache_prompt=False),
                      sort_keys=True, separators=(",", ":")).encode()


def measure(client, reads, name, width, i):
    data = body(name)
    before = reads()
    start = time.perf_counter()
    client.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    response = client.getresponse()
    if response.status != 200:
        raise RuntimeError(f"unexpected HTTP {response.status}")
    first = []

    def clock():
        now = time.perf_counter()
        if not first:
            first.append(reads())
        return now

    times, reply, usage, counters = bench.stream(response, clock)
    response.read()
    after = reads()
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached != 0 or times[-1] <= times[0]:
        raise ValueError("prompt reuse or invalid response timing")
    return dict(task=name, position=i, limit=width, prompt_tokens=usage["prompt_tokens"],
                cached_tokens=cached, completion_tokens=usage["completion_tokens"],
                text_events=len(times), ttft_ms=(times[0]-start)*1000,
                elapsed_ms=(times[-1]-times[0])*1000, read_prefill_bytes=first[0]-before,
                read_decode_bytes=after-first[0], draft_tokens=counters.get("draft_n"),
                accepted=counters.get("draft_n_accepted"), input_sha256=hashlib.sha256(data).hexdigest(),
                output_sha256=hashlib.sha256(reply.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=18081)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--choice", type=Path, help="existing lab-only control file")
    group.add_argument("--limit", type=int, choices=(2, 3, 4), help="unchanged server setting")
    parser.add_argument("--tasks", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    args = parser.parse_args()
    reads = bench.ReadCounter(args.server_pid)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=360)
    try:
        with args.out.open("x", encoding="utf8") as out:
            for name in args.tasks:
                reference = None
                for i, width in enumerate(ORDER if args.choice else [args.limit]*3):
                    if args.choice:
                        if args.choice.read_text().strip() not in ("2", "3", "4", "11", "12", "14"):
                            raise ValueError("unexpected lab control value")
                        part = args.choice.with_suffix(".next")
                        with part.open("x") as f:
                            f.write(str(width)+"\n")
                        part.replace(args.choice)
                    row = measure(client, reads, name, width, i)
                    if reference is None:
                        reference = row["output_sha256"]
                    out.write(json.dumps(row, separators=(",", ":"))+"\n")
                    out.flush()
                    ok = row["output_sha256"] == reference
                    print(name, i, width, row["completion_tokens"], row["text_events"],
                          round(row["elapsed_ms"], 2), row["read_decode_bytes"],
                          row["accepted"], row["draft_tokens"], ok, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
