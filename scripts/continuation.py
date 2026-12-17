"""Measure complete, single-slot continuations on an isolated loopback server.

Private fixtures and archived requests stay on the test host. All records
describe client-side timings and counts, with digests in place of text.
The loader accepts only a trusted local slot from the same model and build.
"""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time

import bench
from agentx_pair import send
from agentx_session import post
from agentx_slot import check, idle
from extended import PROMPT

MODEL = "DeepSeek-V4.1-Flash-1214-Q2_K_S"
KEYS = (
    "payload_sha256", "text_sha256", "prompt_tokens", "cached_tokens",
    "completion_tokens", "draft_tokens", "accepted", "events",
)


def load_cases(kind, path):
    if kind == "archived":
        items = [json.loads(x)["payload"] for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
        if len(items) != 3:
            raise ValueError("expected one preparation call and two continuations")
        cases = items[1:]
        for payload in cases:
            if (payload.get("model") != MODEL or payload.get("stream") is not True
                    or payload.get("temperature") != 0 or payload.get("seed") != 42
                    or payload.get("stream_options", {}).get("include_usage") is not True
                    or not 2 <= payload.get("max_completion_tokens", 0) <= 4096):
                raise ValueError("unexpected request settings")
        return cases
    base = dict(model=MODEL, stream=True, stream_options={"include_usage": True})
    if kind == "short":
        cases = []
        for task in "XY":
            payload = json.loads((path / f"prompt-{task}.json").read_text(encoding="utf8"))
            payload.update(base, max_tokens=32, temperature=0, cache_prompt=False)
            cases.append(payload)
        return cases
    base.update(temperature=0.0, seed=42)
    if kind == "code":
        return [dict(base, messages=[{"role": "user", "content": PROMPT}],
                     max_tokens=128, cache_prompt=False)]
    if kind == "prefix":
        case = json.loads(path.read_text(encoding="utf8"))
        return [dict(base, messages=case["msg"], max_tokens=32, cache_prompt=True,
                     chat_template_kwargs={"thinking": False})]
    raise ValueError("unknown workload")


def select(path, mode, epoch):
    if not path:
        if mode != "static":
            raise ValueError("switching modes needs the instrumented test binary and its control file")
        return
    if (path.is_symlink() or not path.is_file() or path.name != "control"
            or not re.fullmatch(r"\d+ [01] \d+\n?", path.read_text(encoding="ascii"))
            or not re.fullmatch(r"\d{1,3}", mode) or not 0 <= int(mode) <= 255):
        raise ValueError("expected an existing dedicated test control file and a valid mode")
    with tempfile.NamedTemporaryFile("w", encoding="ascii", dir=path.parent, delete=False) as f:
        f.write(f"{mode} 0 {epoch}\n")
    Path(f.name).replace(path)


def restore(port, slot, minimum):
    if slot is None:
        return 0.0
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.bin", slot.name) or not slot.is_file():
        raise ValueError("expected a local slot file under the server slot directory")
    start = time.perf_counter_ns()
    response = post(port, "/slots/0?action=restore", {"filename": slot.name}, timeout=100)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    check("restore", response, slot.stat().st_size, minimum)
    return elapsed


def run(args, choose_mode=select):
    if args.workload in ("archived", "prefix") and (not args.slot or not args.cases or args.minimum < 1):
        raise ValueError("archived and prefix cases require a slot, minimum and input file")
    if args.workload in ("short", "code") and args.slot:
        raise ValueError("uncached probes must run without a slot restore")
    cases = load_cases(args.workload, args.cases or Path(__file__).resolve().parents[1] / "analysis")
    if args.pid < 1 or not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 3600:
        raise ValueError("invalid process, port or timeout")
    counter = bench.ReadCounter(args.pid)
    hist = {}
    os.umask(0o077)
    with args.out.open("x", encoding="utf8") as out:
        for trial, mode in enumerate(args.schedule.split(",")):
            idle(args.port)
            choose_mode(args.control_file, mode, trial + 1)
            elapsed = restore(args.port, args.slot, args.minimum)
            for index, payload in enumerate(cases, start=1):
                idle(args.port)
                before = counter()
                _, row, _ = send(args.port, payload, timeout=args.timeout)
                row.update(index=index, trial=trial, mode=mode, restore_ms=elapsed,
                           read_bytes=counter() - before)
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                out.flush()
                expected = payload.get("max_completion_tokens", payload.get("max_tokens"))
                n = row["completion_tokens"]
                if row["events"] != n or n != expected or n < 2:
                    raise ValueError("unexpected number of tokens or nonempty content events")
                if args.prompt and row["prompt_tokens"] != args.prompt:
                    raise ValueError("input token count changed")
                if args.cached is not None and row["cached_tokens"] != args.cached:
                    raise ValueError("prefix reuse changed")
                ref = hist.setdefault(index, row)
                differences = [k for k in KEYS if ref[k] != row[k]]
                times = row["content_ns"]
                ms = (times[-1] - times[0]) / (n - 1) / 1e6
                print(trial, mode, index, n, f"{ms:.2f} ms", f"{1000/ms:.2f} tok/s",
                      f"{row['total_ns']/1e9:.3f} s", f"{row['read_bytes']/1e6:.3f} MB",
                      row["text_sha256"][:10], differences, flush=True)
                if differences and not args.record_mismatch:
                    raise ValueError("continuation does not match the first reply for this index")
    idle(args.port)


def main(choose_mode=select):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=["archived", "prefix", "short", "code"], required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--slot", type=Path)
    parser.add_argument("--minimum", type=int, default=0)
    parser.add_argument("--control-file", type=Path)
    parser.add_argument("--schedule", default="static")
    parser.add_argument("--prompt", type=int)
    parser.add_argument("--cached", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record-mismatch", action="store_true")
    run(parser.parse_args(), choose_mode=choose_mode)


if __name__ == "__main__":
    main()
