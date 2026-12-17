"""Check a model-generated source edit with long, unchanged regions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from agentx_tools import send
from bench import ReadCounter


def fixture(kind, entries, seed):
    if not 3 <= entries <= 128:
        raise ValueError("use 3 to 128 entries")
    labels = ("audit", "tracker", "smoke", "queue", "search", "image", "index", "worker")
    keys = [f"{labels[(seed+i)%len(labels)]}_{i:02d}" for i in range(entries)]
    positions = [entries//3, (entries*2)//3]
    before = [(i*7+seed*3) % 46 + 2 for i in range(entries)]
    after = before.copy()
    for i in positions:
        after[i] += 3
    if kind == "python":
        def render(values):
            body = [f'    "{k}": {v},' for k, v in zip(keys, values)]
            return "\n".join(["REQUEST_LIMITS = {", *body, "}"])
    elif kind == "ini":
        def render(values):
            return "\n".join(["[limits]", *[f"{k} = {v}" for k, v in zip(keys, values)]])
    else:
        raise ValueError("use python or ini")
    source = render(before)
    expected = render(after)
    task = (f"Set {keys[positions[0]]} to {after[positions[0]]} and {keys[positions[1]]}"
            f" to {after[positions[1]]}. Preserve every other line.\n\n{source}")
    req = dict(model="DeepSeek-V4.1-Flash-1214-Q2_K_S", stream=True,
               stream_options=dict(include_usage=True), seed=42, temperature=0,
               max_completion_tokens=min(2048, 20*entries+80),
               messages=[dict(role="system", content=(
                   "Edit the source file and return its complete updated contents. "
                   "Preserve the formatting exactly. No explanation or Markdown fences.")),
                         dict(role="user", content=task)])
    return req, source, expected


def classify(text, source, expected, finish, calls):
    if calls or finish != "stop":
        return "incomplete"
    reply = text.rstrip("\r\n")
    if reply == expected and text[len(expected):] in ("", "\n", "\r\n", "\n\n", "\r\n\r\n"):
        return "correct"
    if reply == source:
        return "unmodified"
    if reply.startswith("```"):
        return "wrapped"
    return "different"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-pid", required=True, type=int)
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--kind", choices=("python", "ini"), default="python")
    parser.add_argument("--entries", type=int, default=18)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("use 1 to 10 repeats")
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    req, src, target = fixture(args.kind, args.entries, args.seed)
    if args.fresh:
        req["cache_prompt"] = False
    reads = ReadCounter(args.server_pid)
    with args.out.open("x") as stream:
        for i in range(args.repeats):
            before = reads()
            start, msg, r = send(args.port, req)
            after = reads()
            if i == 0:
                origin = start
            status = classify(msg["content"], src, target, r["finish"], msg.get("tool_calls"))
            r.update(index=i, seed=args.seed, entries=args.entries, kind=args.kind, fresh=args.fresh,
                     offset_ns=start-origin, read_bytes=after-before, status=status, valid=status=="correct",
                     content_sha256=hashlib.sha256(msg["content"].encode()).hexdigest(),
                     target_sha256=hashlib.sha256(target.encode()).hexdigest())
            stream.write(json.dumps(r, separators=(",", ":"))+"\n")
            stream.flush()
            print(args.kind, args.seed, i, status, r["prompt_tokens"], r["cached_tokens"],
                  r["completion_tokens"], "TTFT", round(r["content_ns"][0]*1e-9, 4),
                  "TTOT", round(r["total_ns"]*1e-9, 4), r["accepted"], r["draft_tokens"],
                  r["reply_sha256"][:12], flush=True)


if __name__ == "__main__":
    main()
