"""Measure saving or restoring an operator-owned slot in an idle test service."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import time
from agentx_session import post
from bench import ReadCounter


def idle(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("GET", "/slots")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("slot status unavailable")
        slots = json.loads(response.read())
        if len(slots) != 1 or slots[0]["id"] != 0 or slots[0]["is_processing"]:
            raise ValueError("expected a single idle test slot")
    finally:
        conn.close()


def check(action, data, size, minimum):
    saving = action == "save"
    tokens = data["n_saved" if saving else "n_restored"]
    nbytes = data["n_written" if saving else "n_read"]
    elapsed = data["timings"][action+"_ms"]
    if (data["id_slot"] != 0 or tokens < minimum or nbytes != size or not size
            or not 0 <= elapsed <= 1_200_000):
        raise ValueError("partial slot operation or unexpectedly short context")
    return dict(action=action, tokens=tokens, size=size, server_ms=elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--server-pid", type=int, required=True)
    p.add_argument("--min-tokens", type=int, default=1)
    p.add_argument("--directory", type=Path, required=True, help="private test server slot directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("action", choices=["save", "restore"])
    p.add_argument("name", help="file name in the private slot directory")
    args = p.parse_args()
    os.umask(0o077)
    slot = args.directory / args.name
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*\.bin", args.name)
            or slot.is_symlink() or not args.directory.is_dir() or args.min_tokens < 1):
        p.error("invalid slot name, directory or token count")
    if args.action == "save" and slot.exists():
        p.error("use a new file for each save")
    if args.action == "restore" and (not slot.is_file() or not slot.stat().st_size):
        p.error("missing or empty snapshot")
    counter = ReadCounter(args.server_pid)
    idle(args.port)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        before = counter()
        start = time.perf_counter_ns()
        data = post(args.port, "/slots/0?action="+args.action, dict(filename=args.name), timeout=1200)
        duration = time.perf_counter_ns()-start
        after = counter()
        row = check(args.action, data, slot.stat().st_size, args.min_tokens)
        row.update(total_ns=duration, read_bytes=after-before)
        idle(args.port)
        out.write(json.dumps(row, separators=(",", ":"))+"\n")
        print(args.action, "tokens", row["tokens"], "bytes", row["size"], "seconds",
              round(duration/1e9, 4), flush=True)


if __name__ == "__main__":
    main()
