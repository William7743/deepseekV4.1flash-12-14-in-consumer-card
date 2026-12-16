"""Materialize a public AgentX trace excerpt locally. Never commit the payloads."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

CASES = {"long": ("82cba15c64ba6bf065188e845a44f3a0815d", 282),
         "mid": ("528995cdde1ebf15ccf0b79aec42dba31ce2", 11)}
SHA = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def select(file):
    import zstandard as zstd
    h = hashlib.sha256()
    picked = {}
    with io.BufferedReader(zstd.open(file, "rb")) as stream:
        for raw in stream:
            h.update(raw)
            if not any(trace.encode() in raw for trace, first in CASES.values()):
                continue
            obj = json.loads(raw)
            for name, (trace, first) in CASES.items():
                if obj["id"] != trace:
                    continue
                if obj["block_size"] != 64 or obj["hash_id_scope"] != "local":
                    raise ValueError("wrong block configuration")
                picked[name] = obj["requests"][first:first+3]
    if h.hexdigest() != SHA or set(picked) != set(CASES):
        raise ValueError("wrong dataset or missing session")
    return picked


def payload(text, limit):
    return dict(model="DeepSeek-V4.1-Flash-1214-Q2_K_S",
                messages=[{"role": "user", "content": text}],
                ignore_eos=True, max_completion_tokens=limit, temperature=0.0, seed=42,
                stream=True, stream_options={"include_usage": True})


def main():
    import importlib.metadata
    from aiperf.common import random_generator as rng
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.dataset.generator.prompt import PromptGenerator
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if importlib.metadata.version("aiperf") != "0.15.0":
        raise ValueError("use the selected AIPerf release")
    rng.init(42)
    data = select(args.trace)
    tokenizer = Tokenizer.from_pretrained(str(args.tokenizer.resolve()), trust_remote_code=False,
                                          resolve_alias=False)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, requests in data.items():
        trace, first = CASES[name]
        gen = PromptGenerator(prompts=None, prefix_prompts=None, tokenizer=tokenizer)
        gen._hash_id_corpus_rng.set_trace_id(trace)
        full = []
        for row in requests:
            if row["type"] != "s" or row["in"] != len(row["hash_ids"])*64:
                raise ValueError("unexpected trace shape")
            full.append(gen._build_token_sequence(row["in"], row["hash_ids"], 64))
        for length in ([512, 1024, 2048, 4096, 8192, 16384, 0] if name == "long" else [0]):
            # Short engineering probes take the last blocks of the same requests.
            # Always retain the relative amount of new context and the completion cap.
            trim = max(0, len(full[0])-length) if length else 0
            key = str(length) if length else name
            with (args.out/(key+".private.jsonl")).open("x", encoding="utf8") as out:
                for i, (tokens, row) in enumerate(zip(full, requests)):
                    text = tokenizer.decode(tokens[trim:])
                    item = dict(trace=trace, index=first+i, tokens=len(tokens)-trim,
                                offset_s=round(row["t"]-requests[0]["t"], 6),
                                payload=payload(text, row["out"]))
                    out.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"))+"\n")
                    print(key, i, item["tokens"], row["out"], item["offset_s"], len(text), flush=True)


if __name__ == "__main__":
    main()
