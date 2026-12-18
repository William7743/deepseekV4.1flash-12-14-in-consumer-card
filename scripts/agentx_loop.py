"""A four-reply coding-agent task, in memory or in a temporary local directory."""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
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

POLICIES = ("auto", "scoped", "named", "guide", "focus", "json", "retain", "brief", "recall")
PROJECTS = {
    "workers": ("conf/workers.toml", "queue-worker", "max_attempts"),
    "images": ("settings/images.toml", "asset-resizer", "retry_limit"),
    "events": ("config/delivery.toml", "event-router", "max_retries"),
    "fetch": ("jobs/limits.toml", "remote-fetch", "batch_count"),
}
INSTRUCTIONS = (
    "Read the requested file once.",
    "The read succeeded. Replace the requested line once. Preserve the exact old line.",
    "The edit succeeded. Run the checks once. Use the package named in the user request. "
    "A directory or file name cannot identify the package.",
    "The checks passed. Return only the receipt from the last result.",
)
BRIEF = ("Read the file.", "Make the requested edit now.",
         "Now run checks on the package named by the user.", "Return the receipt only.")


def fixture(seed, lines, feedback="raw", project="workers"):
    if not 2 <= lines <= 50000:
        raise ValueError("use 2 to 50000 lines")
    if project not in PROJECTS:
        raise ValueError("unknown project")
    path, package, key = PROJECTS[project]
    old = key + " = " + str(2+seed%4)
    new = key + " = " + str(6+seed%3)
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
            f"In {path}, update {key} to {new.split()[-1]} for {package}. Keep the spacing. "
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


class ConfigFile:
    """Perform only the three fixture operations. Never interpret a model-provided command."""
    def __init__(self, root, project, steps):
        try:
            import tomllib as toml
        except ImportError:
            import tomli as toml
        self.parse = toml.loads
        self.path, self.package, self.key = PROJECTS[project]
        self.file = root/self.path
        self.file.parent.mkdir()
        self.original = steps[0][2]
        self.desired = self.parse(self.original)
        self.desired["requests"][self.key] = int(steps[1][1]["new"].split()[-1])
        # The fixture receipt hashes the UTF-8 bytes, including line endings.
        self.file.write_bytes(self.original.encode("utf-8"))
        self.stage = 0
        self.file_sha256 = None

    def __call__(self, name, args):
        if self.stage >= 3 or name != TOOLS[self.stage]["function"]["name"]:
            raise ValueError("wrong tool order")
        if name == "read_config" and args == dict(path=self.path):
            result = self.file.read_text(encoding="utf-8")
        elif (name == "replace_line" and set(args) == {"path", "old", "new"}
              and args["path"] == self.path):
            old, new = args["old"], args["new"]
            body = self.file.read_text(encoding="utf-8")
            lines = body.split("\n")
            if (body != self.original or lines.count(old) != 1 or old == new
                    or len(new.splitlines()) != 1 or any(c in new for c in "\r\n")):
                raise ValueError("invalid change")
            lines[lines.index(old)] = new
            updated = "\n".join(lines)
            if self.parse(updated) != self.desired:
                raise ValueError("wrong setting")
            self.file.write_bytes(updated.encode("utf-8"))
            result = '{"lines_changed":1}'
        elif name == "run_checks" and args == dict(package=self.package):
            data = self.file.read_bytes()
            text = data.decode("utf-8")
            before, after = self.original.split("\n"), text.split("\n")
            if (len(before) != len(after) or sum(a != b for a, b in zip(before, after)) != 1
                    or self.parse(text) != self.desired):
                raise ValueError("configuration checks failed")
            self.file_sha256 = hashlib.sha256(data).hexdigest()
            result = json.dumps(dict(passed=True, receipt="PASS-"+self.file_sha256[:9]))
        else:
            raise ValueError("unexpected operation or file")
        self.stage += 1
        return result


def advance(payload, step, msg, finish, execute=None):
    name, args, result = step
    if not check_function(msg, finish, name, args):
        return False
    call_id = msg["tool_calls"][0]["id"]
    if any(c["id"] == call_id for m in payload["messages"] for c in m.get("tool_calls", [])):
        return False
    if execute:
        observed = execute(name, json.loads(msg["tool_calls"][0]["function"]["arguments"]))
        if observed != result:
            raise ValueError("executed result does not match fixture")
        result = observed
    payload["messages"].extend([msg, dict(role="tool", tool_call_id=call_id, content=result)])
    return True


def choose(payload, index, policy):
    """Restrict available actions for a fixed workflow, never their arguments."""
    if policy not in POLICIES or index not in range(4):
        raise ValueError("invalid workflow stage")
    if policy in ("json", "recall"):
        request = {k: v for k, v in payload.items() if k not in ("tools", "tool_choice")}
        if index != 3:
            fn = TOOLS[index]["function"]
            schema = fn["parameters"]
            request["response_format"] = dict(type="json_schema", json_schema=dict(
                name=fn["name"], strict=True, schema=schema))
            prompt = (INSTRUCTIONS[index] + " Reply with just a JSON object of arguments for "
                      + fn["name"] + ". Fields are " + ", ".join(schema["required"]) + ".")
            if policy == "recall" and index == 2:
                # Copy the user's entire original request without extracting the package.
                source = payload["messages"][1]
                if source["role"] != "user":
                    raise ValueError("missing original request")
                prompt = "Original user request\n" + source["content"] + "\n\n" + prompt
        else:
            prompt = INSTRUCTIONS[index]
        request["messages"] = payload["messages"]+[dict(role="user", content=prompt)]
        return request
    if policy in ("guide", "focus", "retain", "brief") and index:
        directions = BRIEF if policy == "brief" else INSTRUCTIONS
        messages = payload["messages"]+[dict(role="user", content=directions[index])]
        if policy != "focus":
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


def advance_json(payload, request, step, msg, finish, execute=None):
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
    if execute:
        observed = execute(name, dict(pairs))
        if observed != result:
            raise ValueError("executed result does not match fixture")
        result = observed
    payload["messages"] = request["messages"]+[msg, dict(
        role="user", content=f"Result of {name}\n{result}")]
    return True


def commit_tool(payload, request, policy, step, msg, finish, execute=None):
    if policy in ("json", "recall"):
        return advance_json(payload, request, step, msg, finish, execute)
    if policy in ("retain", "brief"):
        # Keep exactly what the model saw. Do not record an invalid action.
        candidate = dict(payload, messages=list(request["messages"]))
        if not advance(candidate, step, msg, finish, execute):
            return False
        payload["messages"] = candidate["messages"]
        return True
    return advance(payload, step, msg, finish, execute)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lines", type=int, default=32)
    p.add_argument("--seed", type=int, default=219)
    p.add_argument("--feedback", choices=("raw", "structured", "progress"), default="raw")
    p.add_argument("--policy", choices=POLICIES, default="auto")
    p.add_argument("--project", choices=PROJECTS, default="workers")
    p.add_argument("--filesystem", action="store_true", help="execute the local tools on a temporary file")
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--server-pid", required=True, type=int)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-file-tokens", type=int, default=0,
                   help="minimum total input count after adding the file")
    args = p.parse_args()
    if args.filesystem and args.feedback != "raw":
        p.error("the file-backed tools produce raw observations")
    os.umask(0o077)
    payload, steps, receipt = fixture(args.seed, args.lines, args.feedback, args.project)
    reads = ReadCounter(args.server_pid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as scope:
        execute = None
        if args.filesystem:
            root = Path(scope.enter_context(tempfile.TemporaryDirectory()))
            execute = ConfigFile(root, args.project, steps)
        stream = scope.enter_context(args.out.open("x"))
        for i in range(4):
            before = reads()
            request = choose(payload, i, args.policy)
            start, msg, row = send(args.port, request)
            after = reads()
            if i == 0:
                origin = start
            if i < 3:
                stage = steps[i][0]
                tick = time.perf_counter_ns()
                ok = commit_tool(payload, request, args.policy, steps[i], msg, row["finish"], execute)
                row["action_ns"] = time.perf_counter_ns() - tick
            else:
                stage = "receipt"
                ok = (row["finish"] == "stop" and not msg.get("tool_calls")
                      and msg["content"].strip() == receipt)
            row.update(lines=args.lines, seed=args.seed, feedback=args.feedback, policy=args.policy,
                       index=i, stage=stage, offset_ns=start-origin,
                       read_bytes=after-before, valid=ok, project=args.project)
            if execute:
                row.update(filesystem=True, executed=execute.stage, file_sha256=execute.file_sha256)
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
