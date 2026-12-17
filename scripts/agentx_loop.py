"""A four-reply coding-agent task. All tools are local in-memory fixtures."""
import argparse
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lines", type=int, default=32)
    p.add_argument("--seed", type=int, default=219)
    p.add_argument("--feedback", choices=("raw", "structured", "progress"), default="raw")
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
            start, msg, row = send(args.port, payload)
            after = reads()
            if i == 0:
                origin = start
            if i < 3:
                stage = steps[i][0]
                ok = advance(payload, steps[i], msg, row["finish"])
            else:
                stage = "receipt"
                ok = (row["finish"] == "stop" and not msg.get("tool_calls")
                      and msg["content"].strip() == receipt)
            row.update(lines=args.lines, seed=args.seed, feedback=args.feedback,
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
