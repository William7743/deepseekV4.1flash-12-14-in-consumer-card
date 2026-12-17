"""Audit exact edits before comparing time to the complete reply."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from agent_tools import rows
from agent_ttot import timing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from agentx_rewrite import fixture
from compare_agentx import digest
sys.path.pop(0)


def content_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def audit(records):
    if not records:
        raise ValueError("no replays")
    first = records[0]
    fields = ("kind", "entries", "seed", "fresh")
    key = tuple(first[f] for f in fields)
    payload, _, target = fixture(*key[:3])
    if first["fresh"]:
        payload["cache_prompt"] = False
    request = digest(payload)
    correct = {}
    for ending in ("", "\n", "\r\n", "\n\n", "\r\n\r\n"):
        text = target+ending
        correct[content_hash(text)] = digest(dict(role="assistant", content=text))
    previous = 0
    result = []
    for i, r in enumerate(records):
        times = timing(r)
        if (r["index"] != i or (not i and r["offset_ns"]) or r["offset_ns"]<previous
                or tuple(r[f] for f in fields) != key
                or request != r["payload_sha256"] or request != r["normalized_payload_sha256"]
                or r["target_sha256"] != content_hash(target)
                or r["completion_tokens"] > payload["max_completion_tokens"]
                or r["accepted"] < 0 or r["draft_tokens"] < r["accepted"]
                or r["prompt_tokens"] != first["prompt_tokens"]
                or (r["fresh"] and r["cached_tokens"])
                or not 0 < r["headers_ns"] <= r["content_ns"][0]
                or r["read_bytes"] < 0):
            raise ValueError("inconsistent run")
        previous = r["offset_ns"]+r["total_ns"]
        ok = r["finish"]=="stop" and r["content_sha256"] in correct
        if (r["valid"] is not ok or (r["status"] == "correct") != ok
                or (ok and r["reply_sha256"] != correct[r["content_sha256"]])):
            raise ValueError("output does not match reported status")
        times.update(exact=ok, tokens=r["completion_tokens"], cached=r["cached_tokens"],
                     accepted=r["accepted"], proposed=r["draft_tokens"])
        if ok:
            if r["predicted_ms"] <= 0 or r["completion_tokens"] < 2:
                raise ValueError("invalid decode timing")
            times.update(model_tps=(r["completion_tokens"]-1)*1000/r["predicted_ms"],
                         end_to_end_tps=r["completion_tokens"]/times["ttot"])
            if r["events"]==r["completion_tokens"] and times["content"]>0:
                times["stream_tps"] = (r["completion_tokens"]-1)/times["content"]
        result.append(times)
    return result


def matched(left, right, warm=False):
    a, b = audit(left), audit(right)
    if len(a)!=len(b) or (warm and len(a)<2):
        raise ValueError("unpaired trials")
    fields = ("payload_sha256", "prompt_tokens", "cached_tokens", "completion_tokens",
              "content_sha256", "reply_sha256", "finish")
    off = int(warm)
    for i in range(off, len(a)):
        if (not a[i]["exact"] or not b[i]["exact"] or (warm and not left[i]["cached_tokens"])
                or any(left[i][k]!=right[i][k] for k in fields)):
            raise ValueError(f"different answers, inputs or caches on trial {i}")
    baseline, candidate = [median(row["ttot"] for row in data[off:]) for data in (a, b)]
    return dict(n=len(a)-off, reference_s=baseline, candidate_s=candidate,
                reduction_percent=100*(1-candidate/baseline))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="+", type=Path)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--warm", action="store_true")
    args = p.parse_args()
    if args.pair:
        if len(args.file) != 2:
            p.error("use --pair with two measurements")
        print(json.dumps(matched(*map(rows, args.file), warm=args.warm), indent=2))
    else:
        for f in args.file:
            print(f, json.dumps(audit(rows(f)), indent=2))
