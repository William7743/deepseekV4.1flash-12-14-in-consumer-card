"""Classify rejected edit actions using only deterministic test fixtures."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from agent_tools import check, rows

BASE = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/tools/protocol"


def call_digest(name, **arguments):
    fn = dict(name=name, arguments=json.dumps(arguments, separators=(",", ":")))
    msg = dict(role="assistant", content="", tool_calls=[dict(
        id="fixture-0", type="function", function=fn)])
    return hashlib.sha256(json.dumps(msg, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def diagnose(data):
    result = check(data)
    if result["valid"]:
        return "completed"
    bad = data[result["failed_index"]]
    if bad["stage"] == "replace_line" and bad["reply_sha256"] == data[0]["reply_sha256"]:
        if bad["reply_sha256"] == call_digest("read_config", path="conf/workers.toml"):
            return "second read"
    if (bad["stage"] == "run_checks"
            and bad["reply_sha256"] == call_digest("run_checks", package="conf")):
        return "directory used as package"
    return "other"


def report():
    counts = Counter()
    for path in sorted(BASE.glob("*.jsonl")):
        data = rows(path)
        key = (data[0].get("policy", "auto"), diagnose(data), data[1]["cached_tokens"])
        counts[key] += 1
    return counts


if __name__ == "__main__":
    for (policy, category, reused), count in report().items():
        print(policy, category, "edit prefix reused", reused, "trials", count)
