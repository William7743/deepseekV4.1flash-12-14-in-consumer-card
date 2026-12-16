"""Run a local two-turn agent task with a synthetic, deterministic build log."""
import argparse
from copy import deepcopy
import hashlib
import http.client
import json
import os
from pathlib import Path
import time

from agentx_session import post
from bench import ReadCounter
from compare_agentx import digest

TOOL = dict(type="function", function=dict(
    name="lookup_run", description="Get a build's artifact name and failure code from its run ID.",
    parameters=dict(type="object", required=["run_id"], additionalProperties=False,
                    properties={"run_id": {"type": "string", "description": "Exact ID, including the R prefix"}})))


def fixture(rows, seed):
    if not 3 <= rows <= 50000:
        raise ValueError("invalid row count")
    target = (rows * 47) // 100
    lines = []
    for i in range(rows):
        serial = hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()
        run = "R%07d" % ((i * 11939 + seed * 17) % 10_000_000)
        job = ("lint", "build", "test", "package")[int(serial[3], 16) % 4]
        status = "RELEASE_CANDIDATE" if i == target else ("PASSED", "RETRY", "SKIPPED")[i % 3]
        if i == target:
            wanted = run
        lines.append(f"{run} {job} {serial[:10]} {status}")
    system = ("You are a build assistant. Read the log and make exactly one lookup_run tool call "
              "using the ID on the unique RELEASE_CANDIDATE line. Do not guess the tool result. "
              "When the tool replies, return just the artifact, one space, and the error_code. "
              "No other words or punctuation.")
    user = "Build log (run_id job revision status)\n" + "\n".join(lines)
    user += "\nLook up the RELEASE_CANDIDATE and report its artifact and error code."
    payload = dict(messages=[dict(role="system", content=system), dict(role="user", content=user)],
                   model="DeepSeek-V4.1-Flash-1214-Q2_K_S", tools=[TOOL], tool_choice="auto",
                   stream=True, stream_options={"include_usage": True}, temperature=0, seed=42,
                   max_completion_tokens=128)
    return payload, wanted


def count(port, payload):
    template = {k: payload[k] for k in ("messages", "tools", "tool_choice")}
    rendered = post(port, "/apply-template", template)["prompt"]
    return len(post(port, "/tokenize", dict(content=rendered, add_special=False,
                                            parse_special=True))["tokens"])


def size(port, rows, seed, minimum):
    for _ in range(6):
        payload, wanted = fixture(rows, seed)
        length = count(port, payload)
        if length >= minimum:
            return payload, wanted, rows, length
        rows = max(rows + 1, int(rows * minimum / length) + 2)
    raise ValueError("could not reach requested context")


def packet_stream(response, start, clock=time.perf_counter_ns):
    """Consume every event, including usage after the finish event and the HTTP trailer."""
    times, parts, reasoning = [], [], []
    calls, usage, timings = {}, {}, {}
    finish = done = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        at = clock() - start
        raw = line[5:].strip()
        if raw == b"[DONE]":
            done = at
            break
        body = json.loads(raw)
        if "error" in body:
            raise ValueError("server returned an error event")
        usage = body.get("usage") or usage
        timings = body.get("timings") or timings
        for choice in body.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("unexpected choice")
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            visible = delta.get("content") or ""
            parts.append(visible)
            reasoning.append(delta.get("reasoning_content") or "")
            for frag in delta.get("tool_calls") or []:
                index = frag["index"]
                if type(index) is not int or index < 0:
                    raise ValueError("bad tool call index")
                item = calls.setdefault(index, dict(id="", type="function",
                                                    function=dict(name="", arguments="")))
                if frag.get("type", "function") != "function":
                    raise ValueError("unexpected tool type")
                if frag.get("id"):
                    if item["id"] and item["id"] != frag["id"]:
                        raise ValueError("tool call ID changed")
                    item["id"] = frag["id"]
                for key in ("name", "arguments"):
                    value = (frag.get("function") or {}).get(key) or ""
                    item["function"][key] += value
                    visible = visible or value
            if visible:
                times.append(at)
    response.read()
    end = clock() - start
    if (not times or not finish or not done or not usage or not 0 < times[0] <= times[-1] <= done <= end
            or sorted(calls) != list(range(len(calls)))):
        raise ValueError("incomplete stream")
    msg = dict(role="assistant", content="".join(parts))
    if calls:
        msg["tool_calls"] = [calls[k] for k in range(len(calls))]
    if any(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    return msg, dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                     cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                     finish=finish, events=len(times), content_ns=times, done_ns=done, total_ns=end,
                     prompt_ms=timings.get("prompt_ms"), predicted_ms=timings.get("predicted_ms"),
                     draft_tokens=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"))


def normalized(obj):
    """Keep wire IDs on the next request. Remove only generated IDs when comparing runs."""
    copy = deepcopy(obj)
    ids = {}
    for msg in copy.get("messages", [copy]):
        for call in msg.get("tool_calls", []):
            call["id"] = ids.setdefault(call["id"], f"fixture-{len(ids)}")
        if msg.get("role") == "tool":
            msg["tool_call_id"] = ids[msg["tool_call_id"]]
    return copy


def send(port, payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=72000)
    try:
        start = time.perf_counter_ns()
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        headers = time.perf_counter_ns()-start
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        msg, row = packet_stream(response, start)
        row.update(headers_ns=headers, payload_sha256=digest(payload), normalized_payload_sha256=digest(normalized(payload)),
                   reply_sha256=digest(normalized(msg)))
        return start, msg, row
    finally:
        conn.close()


def valid_call(msg, finish, wanted):
    return check_function(msg, finish, "lookup_run", dict(run_id=wanted))


def check_function(msg, finish, name, arguments):
    calls = msg.get("tool_calls", [])
    if finish != "tool_calls" or len(calls) != 1 or not calls[0].get("id"):
        return False
    fn = calls[0]["function"]
    if fn["name"] != name:
        return False
    try:
        pairs = json.loads(fn["arguments"], object_pairs_hook=list)
    except (TypeError, ValueError):
        return False
    return (isinstance(pairs, list) and len(pairs) == len(arguments)
            and all(isinstance(pair, tuple) and len(pair) == 2 for pair in pairs)
            and dict(pairs) == arguments)


def followup(payload, msg, wanted, branch):
    # No dispatch, shell or network access. The tool result is a local test fixture.
    tag = hashlib.sha256(f"{wanted}-{branch}".encode()).hexdigest()
    result = dict(artifact="pkg-"+tag[:8]+".zip", error_code="E"+str(int(tag[8:12], 16)))
    receipt = dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"],
                   content=json.dumps(result, separators=(",", ":")))
    return dict(payload, messages=payload["messages"]+[msg, receipt]), " ".join(result.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--rows", type=int, default=86)
    p.add_argument("--seed", type=int, default=219)
    p.add_argument("--min-input", type=int, default=0)
    p.add_argument("--branches", type=int, choices=range(1, 9), default=2)
    p.add_argument("--server-pid", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--inspect", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    payload, wanted, rows, length = size(args.port, args.rows, args.seed, args.min_input)
    print("Rows", rows, "template tokens", length, "digest", digest(payload), flush=True)
    if args.inspect:
        return
    if not args.server_pid or not args.out:
        p.error("use --inspect or supply --server-pid and a new --out file")
    reads = ReadCounter(args.server_pid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        origin = None
        for i in range(args.branches + 1):
            if i:
                req, expected = followup(payload, first, wanted, i)
            else:
                req = payload
            before = reads()
            start, msg, row = send(args.port, req)
            after = reads()
            if not i:
                origin = start
                first = msg
                ok = valid_call(first, row["finish"], wanted)
            else:
                ok = (row["finish"] == "stop" and not msg.get("tool_calls")
                      and msg["content"].strip() == expected)
            row.update(rows=rows, seed=args.seed, index=i, offset_ns=start-origin,
                       read_bytes=after-before, valid=ok, template_tokens=length)
            stream.write(json.dumps(row, separators=(",", ":"))+"\n")
            stream.flush()
            print(i, "valid", ok, row["finish"], row["prompt_tokens"], row["cached_tokens"],
                  row["completion_tokens"], "TTFT", round(row["content_ns"][0]/1e9, 4),
                  "TTOT", round(row["total_ns"]/1e9, 4),
                  "elapsed", round((row["offset_ns"]+row["total_ns"])/1e9, 4), flush=True)
            if not ok or row["prompt_tokens"] < args.min_input:
                raise ValueError("task or context check failed")


if __name__ == "__main__":
    main()
