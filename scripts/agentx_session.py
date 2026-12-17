"""Time AgentX-shaped calls. Serialize or preserve the original arrival offsets."""
import argparse
import concurrent.futures as futures
import http.client
import json
import os
from pathlib import Path
import time
import bench
from agentx_pair import send
from compare_agentx import digest


def select(items, catalog, indices, timing):
    """Require exact source metadata and request bodies before measuring an extension."""
    if (timing not in {"arrival", "serial", "inspect"} or not 1 <= len(indices) <= 6
            or indices != sorted(set(indices))):
        raise ValueError("supply one to six increasing indices and use serial, arrival or inspect")
    if len(items) != len(catalog):
        raise ValueError("partial source")
    selection = []
    for item, wanted in zip(items, catalog):
        meta = item.copy()
        payload = meta.pop("payload")
        meta.update(max_tokens=payload["max_completion_tokens"], payload_sha256=digest(payload))
        if meta != wanted or payload["temperature"] != 0 or meta["tokens"] < 131072:
            raise ValueError("changed extension metadata or payload")
        if meta["index"] in indices:
            selection.append(item)
    if [item["index"] for item in selection] != indices:
        raise ValueError("missing index")
    if any(a["offset_s"] > b["offset_s"] for a, b in zip(selection, selection[1:])):
        raise ValueError("source order changed")
    return selection


def post(port, path, data, timeout=120):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(data, ensure_ascii=False).encode("utf8")
        c.request("POST", path, body, {"Content-Type": "application/json"})
        response = c.getresponse()
        if response.status != 200:
            raise ValueError(f"unexpected {path} status {response.status}")
        return json.loads(response.read())
    finally:
        c.close()


def inspect(port, requests):
    previous = []
    for i, r in enumerate(requests):
        prompt = post(port, "/apply-template", dict(messages=r["payload"]["messages"]))["prompt"]
        ids = post(port, "/tokenize", dict(content=prompt, add_special=False, parse_special=True))["tokens"]
        n = 0
        for a, b in zip(previous, ids):
            if a != b:
                break
            n += 1
        print(i, r["tokens"], len(ids), "shared", n, flush=True)
        previous = ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--server-pid", required=True, type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--timing", choices=("inspect", "arrival", "serial", "tail", "first"), default="serial")
    p.add_argument("--save", help="new slot snapshot name, written after all replies")
    p.add_argument("--select", type=int, nargs="+", help="run selected public extension indices")
    p.add_argument("--catalog", type=Path, help="expected extension lengths and digests")
    args = p.parse_args()
    os.umask(0o077)
    items = list(map(json.loads, args.case.read_text().splitlines()))
    if args.select is not None or args.catalog:
        if not args.catalog or not args.select:
            p.error("use both --select and --catalog for an extension")
        items = select(items, json.loads(args.catalog.read_text()), args.select, args.timing)
    elif len(items) != 3 or any(r["payload"]["temperature"] != 0 for r in items):
        raise ValueError("expected three deterministic calls")
    if args.timing == "inspect":
        inspect(args.port, items)
        return
    if not args.out:
        p.error("supply a new --out file")
    reads = bench.ReadCounter(args.server_pid)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        def write(i, start, answer, io_delta):
            t, r, _ = answer
            item = items[i]
            if r["completion_tokens"] != item["payload"]["max_completion_tokens"]:
                raise ValueError("number of completions differs")
            if args.select and (r["prompt_tokens"] < 131072 or r["payload_sha256"] != digest(item["payload"])):
                raise ValueError("unexpected extension request")
            row = dict(trace=item["trace"], index=item["index"], source_tokens=item["tokens"],
                       source_offset_s=item["offset_s"], offset_ns=t-start,
                       timing=args.timing, read_bytes=io_delta, **r)
            stream.write(json.dumps(row, separators=(",", ":"))+"\n")
            stream.flush()
            print(i, r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"], r["events"],
                  "offset", round(row["offset_ns"]/1e9, 4), "TTFT", round(r["content_ns"][0]/1e9, 4),
                  "TTOT", round(r["total_ns"]/1e9, 4), "prompt_ms", r["prompt_ms"],
                  "decode_ms", r["predicted_ms"], io_delta, r["text_sha256"][:12], flush=True)

        print("Start", args.timing, [x["tokens"] for x in items], flush=True)
        if args.timing == "arrival":
            before = reads()
            with futures.ThreadPoolExecutor(len(items)) as pool:
                ready = futures.Future()
                submitted = [pool.submit(send, args.port, items[0]["payload"], ready, 72000)]
                origin = ready.result(timeout=5)
                for item in items[1:]:
                    gap = item["offset_s"] - items[0]["offset_s"]
                    time.sleep(max(0, gap-(time.perf_counter_ns()-origin)*1e-9))
                    submitted.append(pool.submit(send, args.port, item["payload"], None, 72000))
                for i, future in enumerate(submitted):
                    result = future.result()
                    write(i, origin, result, None if i < len(items)-1 else reads()-before)
        else:
            indices = {"tail": [1, 2], "first": [0], "serial": range(len(items))}[args.timing]
            origin = None
            for i in indices:
                before = reads()
                result = send(args.port, items[i]["payload"], timeout=72000)
                if origin is None:
                    origin = result[0]
                write(i, origin, result, reads()-before)
        if args.save:
            if not args.save.isascii() or not args.save.replace("-", "").replace(".", "").isalnum():
                raise ValueError("use a plain slot filename")
            start = time.perf_counter()
            saved = post(args.port, "/slots/0?action=save", dict(filename=args.save), timeout=1200)
            print("Saved", saved.get("n_saved"), saved.get("n_written"), round(time.perf_counter()-start, 3))


if __name__ == "__main__":
    main()
