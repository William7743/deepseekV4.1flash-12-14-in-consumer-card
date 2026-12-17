"""Check complete local and branched coding agent streams before reporting TTOT."""
import argparse
import json
from pathlib import Path
import re


def check(data, minimum=1):
    """Validate one task. Return the first rejected stage if a model action failed."""
    if not data or minimum < 1:
        raise ValueError("missing task or bad token floor")
    first = data[0]
    edit = "lines" in first
    policy = first.get("policy", "auto")
    if edit and (policy not in ("auto", "scoped", "named", "guide", "focus", "json", "retain", "brief", "recall")
                 or first.get("project", "workers") not in ("workers", "images", "events", "fetch")
                 or first.get("feedback", "raw") not in ("raw", "structured", "progress")):
        raise ValueError("unknown edit protocol")
    order = ("read_config", "replace_line", "run_checks", "receipt")
    if (edit and len(data) > 4) or (not edit and len(data) > 9):
        raise ValueError("too many responses")
    last_end = 0
    for i, r in enumerate(data):
        prompt = r["prompt_tokens"]
        times = r["content_ns"]
        if (r["index"] != i or (i == 0 and r["offset_ns"] != 0)
                or r["offset_ns"] < last_end or not times or times != sorted(times)
                or r["events"] != len(times)
                or not 0 < r["headers_ns"] <= times[0] <= times[-1] <= r["done_ns"] <= r["total_ns"]
                or r["completion_tokens"] < 1 or not 0 <= r["cached_tokens"] <= prompt
                or prompt < 1 or ((i or not edit) and prompt < minimum)
                or r["read_bytes"] < 0 or type(r["valid"]) is not bool):
            raise ValueError("incomplete, overlapping or inconsistent response")
        for name in ("payload_sha256", "normalized_payload_sha256", "reply_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", r[name]):
                raise ValueError("invalid digest")
        same = ("seed", "lines") if edit else ("seed", "rows", "template_tokens")
        if (any(first[k] != r[k] for k in same) or (edit and r["stage"] != order[i])
                or r.get("feedback", "raw") != first.get("feedback", "raw")
                or r.get("project", "workers") != first.get("project", "workers")
                or r.get("filesystem", False) != first.get("filesystem", False)
                or r.get("policy", "auto") != first.get("policy", "auto")):
            raise ValueError("different task")
        if r.get("filesystem", False):
            expected = min(3, i + int(r["valid"]))
            if (not edit or r.get("feedback") != "raw" or r.get("executed") != expected
                    or (expected < 3 and r.get("file_sha256") is not None)
                    or (expected == 3 and not re.fullmatch("[0-9a-f]{64}", r.get("file_sha256") or ""))
                    or (i == 3 and data[2]["file_sha256"] != r["file_sha256"])
                    or (i < 3 and r.get("action_ns", 0) <= 0)):
                raise ValueError("inconsistent tool execution")
        if i and data[i-1].get("action_ns", 0) > r["offset_ns"]-last_end:
            raise ValueError("execution time outside the two requests")
        if not edit and (first["template_tokens"] != first["prompt_tokens"]
                         or (i and prompt <= first["prompt_tokens"])):
            raise ValueError("inconsistent usage")
        if not r["valid"]:
            if i+1 != len(data):
                raise ValueError("run continued past first failure")
            return dict(valid=False, failed_index=i, until_failure_s=(r["offset_ns"]+r["total_ns"])*1e-9)
        function_turn = i < (3 if edit else 1) and not (edit and policy in ("json", "recall"))
        if r["finish"] != ("tool_calls" if function_turn else "stop"):
            raise ValueError("unexpected finish reason")
        last_end = r["offset_ns"]+r["total_ns"]
    if (len(data) != 4 if edit else len(data) < 2):
        raise ValueError("incomplete task")
    if len({r["normalized_payload_sha256"] for r in data}) != len(data):
        raise ValueError("duplicate request")
    if not edit and len({r["reply_sha256"] for r in data[1:]}) != len(data)-1:
        raise ValueError("duplicate result across branches")
    return dict(valid=True, wall_s=last_end*1e-9, first_s=first["total_ns"]*1e-9,
                follow_s=(last_end-first["total_ns"])*1e-9,
                reads_gb=sum(r["read_bytes"] for r in data)*1e-9,
                ttft_s=[r["content_ns"][0]*1e-9 for r in data],
                ttot_s=[r["total_ns"]*1e-9 for r in data])


def compare(left, right, minimum=1):
    a, b = check(left, minimum), check(right, minimum)
    if not (a["valid"] and b["valid"] and len(left) == len(right)):
        raise ValueError("need two complete, successful tasks")
    if (left[0].get("policy", "auto") != right[0].get("policy", "auto")
            or left[0].get("project", "workers") != right[0].get("project", "workers")
            or left[0].get("filesystem", False) != right[0].get("filesystem", False)
            or left[0].get("feedback", "raw") != right[0].get("feedback", "raw")
            or any(left[0].get(k) != right[0].get(k) for k in ("seed", "rows", "lines"))):
        raise ValueError("different task or protocol")
    for x, y in zip(left, right):
        for key in ("normalized_payload_sha256", "reply_sha256", "prompt_tokens",
                    "completion_tokens", "cached_tokens", "finish"):
            if x[key] != y[key]:
                raise ValueError(f"mismatched {key} at {x['index']}")
    return a, b


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="+", type=Path)
    cli.add_argument("--compare", action="store_true", help="require matching requests and replies")
    cli.add_argument("--minimum", type=int, default=1)
    args = cli.parse_args()
    if args.compare:
        if len(args.path) != 2:
            cli.error("--compare requires exactly two files")
        print(json.dumps(compare(*map(rows, args.path), minimum=args.minimum), indent=2))
    else:
        for p in args.path:
            print(p, json.dumps(check(rows(p), args.minimum)))
