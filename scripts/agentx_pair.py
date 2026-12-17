"""Replay three archived AgentX request bodies over loopback and measure completion."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import time

import bench
from compare_agentx import digest, check_response

LENGTHS = [(462, 1), (399, 25), (399, 24)]


def load_requests(source):
    rows = sorted(map(json.loads, source.read_text().splitlines()),
                  key=lambda r: (r["metadata"]["benchmark_phase"] != "warmup",
                                 r["metadata"]["source_outer_idx"]))
    if (len(rows) != 3 or [r["metadata"]["benchmark_phase"] for r in rows] !=
            ["warmup", "profiling", "profiling"]):
        raise ValueError("expected a single warm-up and two profiling requests")
    expected = [check_response(r, p, n) for r, (p, n) in zip(rows, LENGTHS)]
    for row, (_, length) in zip(rows, LENGTHS):
        payload = row["payload"]
        if (payload.get("model") != "DeepSeek-V4.1-Flash-1214-Q2_K_S" or not payload.get("stream")
                or payload.get("max_completion_tokens") != length or payload.get("temperature") != 0
                or payload.get("seed") != 42):
            raise ValueError("incompatible request settings")
    delay = (rows[2]["start_perf_ns"]-rows[1]["start_perf_ns"])*1e-9
    if not 0.045 < delay < 0.065:
        raise ValueError("unexpected interarrival delay")
    return [r["payload"] for r in rows], expected, delay


def send(port, payload, ready=None, timeout=1800, *, on_first_text=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    try:
        start = time.perf_counter_ns()
        if ready is not None:
            ready.set_result(start)
        client.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = client.getresponse()
        headers = time.perf_counter_ns()-start
        if response.status != 200:
            raise ValueError("HTTP " + str(response.status))
        times, parts, usage, counters = [], [], {}, {}
        done = None
        for line in response:
            if not line.startswith(b"data:"):
                continue
            t = time.perf_counter_ns()
            msg = line[5:].strip()
            if msg == b"[DONE]":
                done = t
                break
            event = json.loads(msg)
            for choice in event.get("choices", []):
                content = (choice.get("delta") or {}).get("content")
                if content:
                    if not times and on_first_text is not None:
                        on_first_text()
                    times.append(t)
                    parts.append(content)
            usage = event.get("usage") or usage
            counters = event.get("timings") or counters
        response.read()
        end = time.perf_counter_ns()
        if not done or not times or not usage:
            raise ValueError("incomplete stream")
        text = "".join(parts)
        result = dict(payload_sha256=digest(payload), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                      prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                      cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      events=len(times), headers_ns=headers, content_ns=[t-start for t in times],
                      done_ns=done-start, total_ns=end-start,
                      prompt_ms=counters.get("prompt_ms"), predicted_ms=counters.get("predicted_ms"),
                      draft_tokens=counters.get("draft_n"), accepted=counters.get("draft_n_accepted"))
        return start, result, text
    finally:
        client.close()


def toggle(path, value):
    if path is None:
        return
    temp = path.with_name(path.name + ".intent")
    with temp.open("x") as f:
        f.write(str(value)+"\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--profile", type=int)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if bool(args.control) != bool(args.profile):
        parser.error("profile number and control file are a pair")
    os.umask(0o077)
    payloads, refs, delay = load_requests(args.raw)
    io = bench.ReadCounter(args.server_pid)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as output:
        def save(index, reply, origin, reads):
            stamp, result, _ = reply
            key = (result["prompt_tokens"], result["completion_tokens"])
            event = dict(index=index, offset_ns=stamp-origin, read_bytes=reads,
                         matched=key == LENGTHS[index] and result["text_sha256"] == refs[index], **result)
            output.write(json.dumps(event, separators=(",", ":"))+"\n")
            output.flush()
            print(index, key, event["matched"], result["cached_tokens"],
                  round(result["content_ns"][0]/1e9, 4), round(result["total_ns"]/1e9, 4),
                  round((stamp-origin)/1e9, 4), result["prompt_ms"], result["predicted_ms"], reads, flush=True)

        before = io()
        warm = send(args.port, payloads[0])
        save(0, warm, warm[0], io()-before)
        try:
            toggle(args.control, args.profile)
            before = io()
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                ready = concurrent.futures.Future()
                first = pool.submit(send, args.port, payloads[1], ready)
                anchor = ready.result(timeout=5)
                time.sleep(max(0, delay - (time.perf_counter_ns()-anchor)*1e-9))
                second = pool.submit(send, args.port, payloads[2])
                save(1, first.result(), anchor, None)
                save(2, second.result(), anchor, io()-before)
        finally:
            toggle(args.control, 0)


if __name__ == "__main__":
    main()
