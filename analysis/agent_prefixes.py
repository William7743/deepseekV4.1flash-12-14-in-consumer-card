"""Measure adjacent prompt block reuse within public AgentX sessions."""
from collections import Counter
import argparse
import hashlib
import io
import json
import math
import sys
from pathlib import Path

SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
LIMITS = (0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def common(left, right):
    size = min(len(left), len(right))
    for i in range(size):
        if left[i] != right[i]:
            return i
    return size


def summarize(hist):
    count = sum(hist.values())
    if not count:
        return {"n": 0}
    seen = 0
    cuts = {}
    for x, n in sorted(hist.items()):
        seen += n
        for pct in (25, 50, 75, 90, 95, 99):
            if seen >= math.ceil(pct*count/100):
                cuts.setdefault(f"p{pct}", x)
    return dict(n=count, mean=sum(k*v for k, v in hist.items())/count,
                maximum=max(hist), **cuts, le={str(k): sum(v for x, v in hist.items() if x<=k)
                                             for k in LIMITS})


def inspect(trace, h, counts):
    block = trace["block_size"]
    if block != 64 or trace["hash_id_scope"] != "local":
        raise ValueError("unexpected block configuration")
    counts["sessions"] += 1
    inspect_sequence(trace["requests"], block, h, counts, "outer")


def inspect_sequence(requests, block, h, counts, level):
    prev = None
    for r in requests:
        if r["type"] == "subagent":
            counts["subagent_groups"] += 1
            inspect_sequence(r["requests"], block, h, counts, "nested")
            prev = None
            continue
        n, out = r["in"], r["out"]
        ids = r["hash_ids"]
        counts["requests"] += 1
        counts["kind_"+r["type"]] += 1
        counts[level+"_requests"] += 1
        if not all(isinstance(x, int) and x >= 0 for x in (n, out)):
            raise ValueError("invalid length")
        if n>=131072:
            counts["128k_requests"] += 1
        h["input"][n] += 1
        h["output"][out] += 1
        if n != len(ids)*block or not ids:
            counts["partial_or_empty"] += 1
            prev = None
            continue
        if prev is not None and prev["model"]==r["model"]:
            counts["eligible_pairs"] += 1
            counts[level+"_pairs"] += 1
            lcp = common(prev["hash_ids"], ids)*block
            h["shared"][lcp] += 1
            h["new"][n-lcp] += 1
            h["rewind"][prev["in"]-lcp] += 1
            if lcp:
                counts["shares_prefix"] += 1
                counts[level+"_shares_prefix"] += 1
                rew = prev["in"]-lcp
                h[level+"_new"][n-lcp] += 1
                h[level+"_rewind"][rew] += 1
                h[level+"_output"][out] += 1
                h["new_with_prefix"][n-lcp] += 1
                h["rewind_with_prefix"][rew] += 1
                if not rew:
                    counts["extends_or_repeats"] += 1
                    counts[level+"_extensions"] += 1
                    h[level+"_extension_new"][n-lcp] += 1
                if rew and n-lcp:
                    counts["forks"] += 1
                    counts[level+"_forks"] += 1
                    h["fork_rewind"][rew] += 1
                if n >= 131072:
                    h["long_new"][n-lcp] += 1
                    h["long_rewind"][rew] += 1
                    h["long_output"][out] += 1
                    h[level+"_long_new"][n-lcp] += 1
                    h[level+"_long_output"][out] += 1
                if r["type"]==prev["type"]=="s":
                    h["s_rewind"][rew] += 1
                    h["s_new"][n-lcp] += 1
        prev = r


def summarize_stream(stream):
    from collections import defaultdict
    hist = defaultdict(Counter)
    counters = Counter()
    digest = hashlib.sha256()
    for raw in stream:
        digest.update(raw)
        inspect(json.loads(raw), hist, counters)
    if digest.hexdigest() != SHA256:
        raise ValueError("unexpected dataset")
    return dict(sha256=SHA256, counts=dict(counters),
                histograms={k:summarize(v) for k, v in hist.items()})


def run(source):
    if str(source) == "-":
        return summarize_stream(sys.stdin.buffer)
    import zstandard
    with io.BufferedReader(zstandard.open(source, "rb")) as stream:
        return summarize_stream(stream)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="compressed traces or - for uncompressed JSONL")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    stats = run(args.source)
    with args.output.open("x") as f:
        json.dump(stats, f, sort_keys=True, indent=2)
        f.write("\n")
    print(stats["counts"])
