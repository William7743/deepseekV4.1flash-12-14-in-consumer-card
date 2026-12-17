"""Audit native calls, JSON arguments, actual edits and costs of coding tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from agent_tools import check, rows
from agent_ttot import timing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import agentx_loop as loop
from agentx_tools import digest, normalized
sys.path.pop(0)
GUIDED = ROOT/"measurements/agent-ttot/tools/protocol-guided"


def canonical(step, index, policy):
    name, args, _ = step
    if policy in ("json", "recall"):
        return dict(role="assistant", content=json.dumps(args))
    fn = dict(name=name, arguments=json.dumps(args, separators=(",", ":")))
    return dict(role="assistant", content="", tool_calls=[dict(
        id="test"+str(index), type="function", function=fn)])


def audit(data):
    result = check(data)
    first = data[0]
    policy = first["policy"]
    project = first.get("project", "workers")
    payload, steps, receipt = loop.fixture(first["seed"], first["lines"], first["feedback"], project)
    if first.get("filesystem"):
        old, new = (steps[1][1][k] for k in ("old", "new"))
        expected_file = hashlib.sha256(steps[0][2].replace(old, new).encode()).hexdigest()
        for r in data:
            if r["executed"] == 3 and r["file_sha256"] != expected_file:
                raise ValueError("wrong file after checks")
    reason = None
    for i, r in enumerate(data):
        timing(r)
        if not 0 <= r["accepted"] <= r["draft_tokens"]:
            raise ValueError("invalid acceptance counts")
        req = loop.choose(payload, i, policy)
        if digest(normalized(req)) != r["normalized_payload_sha256"]:
            raise ValueError("fixture or history differs")
        if i == 3:
            answer = dict(role="assistant", content=receipt)
        else:
            answer = canonical(steps[i], i, policy)
        if not r["valid"]:
            reason = "other"
            if digest(normalized(answer)) == r["reply_sha256"] and r["finish"] not in ("length", "error"):
                raise ValueError("failure matches expected action")
            if i == 2:
                alternative = (steps[i][0], dict(package=steps[0][1]["path"].split("/")[0]), "")
                if digest(normalized(canonical(alternative, i, policy))) == r["reply_sha256"]:
                    reason = "directory used as package"
            break
        if digest(normalized(answer)) != r["reply_sha256"]:
            raise ValueError("noncanonical reply, inspect separately")
        if i < 3 and not loop.commit_tool(payload, req, policy, steps[i], answer, r["finish"]):
            raise ValueError("inconsistent fixture")
    return dict(policy=policy, project=project, reason=reason, result=result,
                inputs=[r["prompt_tokens"] for r in data],
                reused=[r["cached_tokens"] for r in data],
                new=sum(r["prompt_tokens"]-r["cached_tokens"] for r in data),
                generated=sum(r["completion_tokens"] for r in data),
                prefill_s=sum(r["prompt_ms"] for r in data)/1000,
                decode_s=sum(r["predicted_ms"] for r in data)/1000,
                reads_gb=sum(r["read_bytes"] for r in data)*1e-9,
                tool_s=sum(r.get("action_ns", 0) for r in data)*1e-9 if "action_ns" in first else None)


def compare_native(a, b):
    reports = list(map(audit, (a, b)))
    if not all(r["result"]["valid"] for r in reports):
        raise ValueError("need two valid tasks")
    if any(r["policy"] in ("json", "recall") for r in reports):
        raise ValueError("only native tools")
    for x, y in zip(a, b):
        for k, default in [("lines", None), ("project", "workers"), ("seed", None),
                           ("filesystem", False), ("feedback", "raw"), ("reply_sha256", None),
                           ("completion_tokens", None), ("file_sha256", None)]:
            if x.get(k, default) != y.get(k, default):
                raise ValueError(f"different action or task at {k}")
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs="*")
    args = cli.parse_args()
    for f in args.paths or sorted(GUIDED.glob("*.jsonl")):
        print(f.name, json.dumps(audit(rows(f))))
