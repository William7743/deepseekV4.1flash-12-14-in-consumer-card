"""A four-reply coding-agent task. All tools are local in-memory fixtures."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from agentx_tools import send, check_function
from bench import ReadCounter


def definition(name, description, **fields):
    properties = {key: dict(type="string", description=value) for key, value in fields.items()}
    return dict(type="function", function=dict(name=name, description=description,
                parameters=dict(type="object", properties=properties, required=list(fields),
                                additionalProperties=False)))


TOOLS = [
    definition("read_config", "Read a configuration file.", path="Relative file name"),
    definition("replace_line", "Replace exactly one line. Omit line endings.",
               path="Relative file name", old="Exact existing line", new="Exact replacement"),
    definition("run_checks", "Test the edited configuration.", package="Package name"),
]

POLICIES = ("auto", "scoped", "named", "guide", "focus", "json")
INSTRUCTIONS = (
    "Read the requested file once.",
    "The read succeeded. Replace the requested line once. Preserve the exact old line.",
    "The edit succeeded. Run the checks once. Use the package named in the user request. "
    "A directory or file name cannot identify the package.",
    "The checks passed. Return only the receipt from the last result.",
)


def fixture(seed, lines, feedback="raw"):
    if not 2 <= lines <= 50000:
        raise ValueError("use 2 to 50000 lines")
    path = "conf/workers.toml"
    package = "queue-worker"
    old = "max_attempts = " + str(2+seed%4)
    new = "max_attempts = " + str(6+seed%3)
    conf = ["[requests]"]
    for i in range(lines):
        if i == lines*7//13:
            conf.append(old)
        h = hashlib.sha256(f"{seed}/entry/{i}".encode()).hexdigest()
        conf.append(f'job_{i} = "{h[:10]}"')
    original = "\n".join(conf)
    if original.count(old) != 1:
        raise ValueError("ambiguous fixture")
    edited = original.replace(old, new)
    receipt = "PASS-" + hashlib.sha256(edited.encode()).hexdigest()[:9]
    messages = [
        dict(role="system", content=(
            "You maintain a repository. Use a single requested tool per turn. Read the file first. "
            "Next replace a single line, then run the package checks once. Never invent check results. "
            "After checks pass, respond with just the receipt field, no Markdown or explanation.")),
        dict(role="user", content=(
            f"In {path}, update max_attempts to {new.split()[-1]} for {package}. Keep the spacing. "
            "Don't change anything else. Run checks and give me the receipt.")),
    ]
    payload = dict(messages=messages, model="DeepSeek-V4.1-Flash-1214-Q2_K_S", tools=TOOLS,
                   tool_choice="auto", stream=True, stream_options=dict(include_usage=True),
                   temperature=0, seed=42, max_completion_tokens=160)
    steps = [
        ("read_config", dict(path=path), original),
        ("replace_line", dict(path=path, old=old, new=new), '{"lines_changed":1}'),
        ("run_checks", dict(package=package), json.dumps(dict(passed=True, receipt=receipt))),
    ]
    if feedback not in ("raw", "structured", "progress"):
        raise ValueError("unknown tool feedback format")
    if feedback != "raw":
        # Keep the tool definitions and initial request identical. No changes
        # to tool choice, expected actions, requested edit or stopping rule.
        revised = []
        for i, (name, args, result) in enumerate(steps):
            fields = dict(path=path, content=result) if i == 0 else json.loads(result)
            fields.update(tool=name, status="success")
            if feedback == "progress":
                fields["completed"] = [step[0] for step in steps[:i+1]]
                fields["next"] = steps[i+1][0] if i+1 < len(steps) else "report receipt"
            revised.append((name, args, json.dumps(fields, separators=(",", ":"))))
        steps = revised
    return payload, steps, receipt


def advance(payload, step, msg, finish):
    name, args, result = step
    if not check_function(msg, finish, name, args):
        return False
    call_id = msg["tool_calls"][0]["id"]
    if any(c["id"] == call_id for m in payload["messages"] for c in m.get("tool_calls", [])):
        return False
    payload["messages"].extend([msg, dict(role="tool", tool_call_id=call_id, content=result)])
    return True


def choose(payload, index, policy):
    """Restrict available actions for a fixed workflow, never their arguments."""
    if policy not in POLICIES or index not in range(4):
        raise ValueError("invalid workflow stage")
    if policy == "json":
        request = {k: v for k, v in payload.items() if k not in ("tools", "tool_choice")}
        if index != 3:
            fn = TOOLS[index]["function"]
            schema = fn["parameters"]
            request["response_format"] = dict(type="json_schema", json_schema=dict(
                name=fn["name"], strict=True, schema=schema))
            prompt = (INSTRUCTIONS[index] + " Reply with just a JSON object of arguments for "
                      + fn["name"] + ". Fields are " + ", ".join(schema["required"]) + ".")
        else:
            prompt = INSTRUCTIONS[index]
        request["messages"] = payload["messages"]+[dict(role="user", content=prompt)]
        return request
    if policy in ("guide", "focus") and index:
        messages = payload["messages"]+[dict(role="user", content=INSTRUCTIONS[index])]
        if policy == "guide":
            return dict(payload, messages=messages)
        if index == 3:
            return dict(payload, messages=messages, tool_choice="none")
        item = copy.deepcopy(TOOLS[index])
        if index == 2:
            item["function"]["parameters"]["properties"]["package"]["description"] = (
                "Package specified by the user. Keep the full name including any hyphens.")
        return dict(payload, messages=messages, tools=[item])
    if policy == "auto" or index == 0:
        return payload
    if index == 3:
        return dict(payload, tool_choice="none")
    name = TOOLS[index]["function"]["name"]
    if policy == "scoped":
        return dict(payload, tools=[TOOLS[index]])
    return dict(payload, tool_choice=dict(type="function", function=dict(name=name)))


def advance_json(payload, request, step, msg, finish):
    """The controller chooses the action. The model supplies every argument."""
    name, args, result = step
    if finish != "stop" or msg.get("tool_calls"):
        return False
    try:
        pairs = json.loads(msg["content"], object_pairs_hook=list)
    except (TypeError, ValueError):
        return False
    if (not isinstance(pairs, list) or len(pairs) != len(args)
            or not all(isinstance(item, tuple) and len(item) == 2 for item in pairs)
            or dict(pairs) != args):
        return False
    payload["messages"] = request["messages"]+[msg, dict(
        role="user", content=f"Result of {name}\n{result}")]
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lines", type=int, default=32)
    p.add_argument("--seed", type=int, default=219)
    p.add_argument("--feedback", choices=("raw", "structured", "progress"), default="raw")
    p.add_argument("--policy", choices=POLICIES, default="auto")
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--server-pid", required=True, type=int)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-file-tokens", type=int, default=0,
                   help="minimum total input count after adding the file")
    args = p.parse_args()
    os.umask(0o077)
    payload, steps, receipt = fixture(args.seed, args.lines, args.feedback)
    reads = ReadCounter(args.server_pid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        for i in range(4):
            before = reads()
            request = choose(payload, i, args.policy)
            start, msg, row = send(args.port, request)
            after = reads()
            if i == 0:
                origin = start
            if i < 3:
                stage = steps[i][0]
                if args.policy == "json":
                    ok = advance_json(payload, request, steps[i], msg, row["finish"])
                else:
                    ok = advance(payload, steps[i], msg, row["finish"])
            else:
                stage = "receipt"
                ok = (row["finish"] == "stop" and not msg.get("tool_calls")
                      and msg["content"].strip() == receipt)
            row.update(lines=args.lines, seed=args.seed, feedback=args.feedback, policy=args.policy,
                       index=i, stage=stage, offset_ns=start-origin,
                       read_bytes=after-before, valid=ok)
            stream.write(json.dumps(row, separators=(",", ":"))+"\n")
            stream.flush()
            print(stage, "valid", ok, row["finish"], row["prompt_tokens"], row["cached_tokens"],
                  row["completion_tokens"], "TTFT", round(row["content_ns"][0]/1e9, 4),
                  "TTOT", round(row["total_ns"]/1e9, 4),
                  "elapsed", round((row["offset_ns"]+row["total_ns"])/1e9, 4), flush=True)
            if not ok or (i > 0 and row["prompt_tokens"] < args.min_file_tokens):
                raise ValueError("invalid stage or context too short")


if __name__ == "__main__":
    main()
