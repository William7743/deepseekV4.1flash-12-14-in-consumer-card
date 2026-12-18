"""Recreate fixed-prefix tool-return probes from public AgentX block traces.

These join synthetic tails to a shared 132,159-token checkpoint. They test
cost as a function of appended input, not the semantics of an actual tool.
"""
import argparse
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path

from agentx_long_inputs import SHA
from compare_agentx import digest

# Length, public trace ID and zero-based position of the preceding request.
PAIRS = {
    128: ("4b433e21f63822412e0f27d5473da9ea1322", 258),
    256: ("b9d9b3287a7775ab35b9e26709903d5914cc", 9),
    512: ("d77fa1e0115f7fca67ca88b95a053d3a41bc", 38),
    1280: ("55585e80d717eb04ce0a145395cbcaa15f27", 32),
    1536: ("31dd54e63bd3605ad9ab96003ab1ae8f39f3", 298),
    4096: ("5b6e131844fbcb4a57f8cf516831dc679004", 1936),
}
PREFIX = 132159
KEYS = {"A" + str(n) for n in PAIRS}


def select(path):
    import zstandard

    h = hashlib.sha256()
    wanted = {sid: pos for sid, pos in PAIRS.values()}
    result = {}
    with io.BufferedReader(zstandard.open(path, "rb"), buffer_size=2**20) as stream:
        for raw in stream:
            h.update(raw)
            if not any(key.encode() in raw for key in wanted):
                continue
            data = json.loads(raw)
            sid = data["id"]
            if sid not in wanted:
                continue
            if data["block_size"] != 64 or data["hash_id_scope"] != "local" or sid in result:
                raise ValueError("incompatible trace")
            idx = wanted[sid]
            pair = data["requests"][idx:idx + 2]
            if len(pair) != 2 or any(r["type"] != "s" or len(r["hash_ids"])*64 != r["in"] for r in pair):
                raise ValueError("invalid input shape")
            result[sid] = pair
    if h.hexdigest() != SHA or result.keys() != wanted.keys():
        raise ValueError("expected the pinned, unmodified public corpus")
    return result


def make(trace, history, tokenizer):
    from aiperf.common import random_generator as rng
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.dataset.generator.prompt import PromptGenerator
    from tokenizers import Tokenizer as Raw

    if version("aiperf") != "0.15.0":
        raise ValueError("use AIPerf 0.15.0")
    rng.init(42)
    pairs = select(trace)
    tok = Tokenizer.from_pretrained(str(tokenizer.resolve()), trust_remote_code=False, resolve_alias=False)
    local = Raw.from_file(str(tokenizer / "tokenizer.json"))
    archive = [json.loads(line) for line in history.read_text(encoding="utf8").splitlines()]
    if len(archive) != 3:
        raise ValueError("expected the three-request long archive")
    body = archive[1]["payload"]

    def encode(text):
        return local.encode(text, add_special_tokens=False).ids

    prefix = encode(body["messages"][0]["content"])[:PREFIX - 2]
    if len(prefix) != PREFIX - 2:
        raise ValueError("truncated anchor")
    out = {}
    for length, (sid, _) in PAIRS.items():
        gen = PromptGenerator(prompts=None, prefix_prompts=None, tokenizer=tok)
        gen._hash_id_corpus_rng.set_trace_id(sid)
        for row in pairs[sid]:
            seq = gen._build_token_sequence(row["in"], row["hash_ids"], 64)
        suffix = encode(tok.decode(seq))
        # The pinned template contributes four tokens. The server's measured
        # prompt and cache counts are required independently by first_trials.
        need = PREFIX + length - 4
        take = need - len(prefix)
        for _ in range(6):
            if not 0 < take <= len(suffix):
                raise ValueError("out of tokens")
            text = local.decode(prefix + suffix[-take:], skip_special_tokens=False)
            observed = encode(text)
            if observed[:132150] != prefix[:132150]:
                raise ValueError("prefix changed")
            if len(observed) == need:
                break
            take += need - len(observed)
        else:
            raise ValueError("unstable tokenization")
        msg = dict(role="user", content=text)
        out[f"A{length}"] = [dict(body, messages=[msg], max_completion_tokens=48)]
    return out


def load(path, keys):
    if not path or not path.is_file() or path.is_symlink():
        raise ValueError("use a trusted local append file")
    data = json.loads(path.read_text(encoding="utf8"))
    if set(data) != KEYS:
        raise ValueError("expected the six synthetic variants")
    for key in keys:
        rows = data[key]
        if len(rows) != 1 or rows[0].get("max_completion_tokens") != 48 or not rows[0].get("stream"):
            raise ValueError("unexpected request")
    return {key: data[key] for key in keys}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "history", "tokenizer", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    os.umask(0o077)
    items = make(args.trace, args.history, args.tokenizer)
    with args.output.open("x", encoding="utf8") as target:
        json.dump(items, target, ensure_ascii=False, separators=(",", ":"))
    for key, (body,) in items.items():
        print(key, digest(body))


if __name__ == "__main__":
    main()
