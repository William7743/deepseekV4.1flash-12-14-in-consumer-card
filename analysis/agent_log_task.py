"""Recompute expected branched requests, validate slot usage and time a build-log task."""
import argparse
import json
from pathlib import Path
import sys
from agent_long import checkpoints, dispatch
from agent_tools import check, rows
from agent_ttot import timing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from agentx_tools import fixture, normalized, followup, digest
sys.path.pop(0)


def canonical(entries, seed):
    req, wanted = fixture(entries, seed)
    first = dict(role="assistant", content="", tool_calls=[dict(
        id="test-id", type="function", function=dict(name="lookup_run", arguments=json.dumps(
            dict(run_id=wanted), separators=(",", ":"))))])
    expected = [(digest(req), digest(normalized(first)))]
    for i in (1, 2):
        payload, answer = followup(req, first, wanted, i)
        expected.append((digest(normalized(payload)), digest(dict(role="assistant", content=answer))))
    return expected


def task(data, minimum=131072):
    outcome = check(data, minimum)
    first = data[0]
    expected = canonical(first["rows"], first["seed"])
    if len(data) > 3 or (outcome["valid"] and len(data) != 3):
        raise ValueError("expected one lookup and two independent branches")
    detail = []
    for r, (request, reply) in zip(data, expected):
        t = timing(r)
        if request != r["normalized_payload_sha256"]:
            raise ValueError("input does not match fixture")
        if not 0 <= r["accepted"] <= r["draft_tokens"]:
            raise ValueError("invalid proposal count")
        if r["completion_tokens"] < 2 or r["predicted_ms"] <= 0:
            raise ValueError("missing model timings")
        t.update(valid=r["valid"], exact=reply==r["reply_sha256"], cached=r["cached_tokens"],
                 input=r["prompt_tokens"], output=r["completion_tokens"], prefill_s=r["prompt_ms"]/1000,
                 model_tpot_ms=r["predicted_ms"]/(r["completion_tokens"]-1),
                 model_decode_tps=(r["completion_tokens"]-1)*1000/r["predicted_ms"])
        detail.append(t)
    if outcome["valid"]:
        outcome["first_branch_s"] = (data[1]["offset_ns"]+data[1]["total_ns"])/1e9
    return dict(outcome=outcome, calls=detail)


def audit(path):
    data = rows(path/"longtool.jsonl")
    first = task(data)
    if data[0]["cached_tokens"] != 0:
        raise ValueError("unexpected cache on cold attempt")
    events = rows(path/"events.jsonl")
    first["slots"] = dispatch(data, events, final_draft_cap=2)
    first["samples"] = checkpoints(rows(path/"stats.jsonl"))
    if (not first["samples"]["markers"] or
            first["samples"]["markers"][-1][0] > data[0]["prompt_tokens"]):
        raise ValueError("invalid prompt progress")
    slot = json.loads((path/"after.json").read_text())
    if (slot["action"] != "save" or slot["size"] < 1
            or slot["tokens"] != events[-1]["slot_tokens"]
            or not 0 < slot["server_ms"] <= slot["total_ns"]/1e6):
        raise ValueError("unmatched slot")
    first["saved"] = slot["tokens"]
    result = {"first": first}
    if (path/"repeat.jsonl").exists():
        second = rows(path/"repeat.jsonl")
        result["repeat"] = task(second)
        result["same_requests"] = [r["normalized_payload_sha256"] for r in data] == [
            r["normalized_payload_sha256"] for r in second]
        result["same_replies"] = [r["reply_sha256"] for r in data] == [r["reply_sha256"] for r in second]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
