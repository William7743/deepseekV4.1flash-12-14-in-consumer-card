"""Time two repeated branches with or without an explicit slot refresh."""

from pathlib import Path
import argparse
import json
import time
import os
import bench
from agentx_slot import idle
from agentx_pair import send
from continuation import restore, load_cases
from history_probe import select


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--slot", type=Path, required=True)
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    items = load_cases("archived", a.cases)
    reads = bench.ReadCounter(int((a.root / "pid").read_text()))
    os.umask(0o077)
    with a.out.open("x") as f:
        for i, action in enumerate(
            (
                "setup",
                "resident-setup",
                "restore-setup",
                "resident-setup",
                "restore",
                "resident",
                "resident",
                "restore",
                "resident",
                "restore",
                "restore",
                "resident",
            )
        ):
            idle(a.port)
            select(a.root / "control", "tail", i + 1)
            t = time.perf_counter_ns
            start = t()
            before = reads()
            refresh = action in ("setup", "restore-setup", "restore")
            restore_ms = restore(a.port, a.slot, 132270) if refresh else 0.0
            load_bytes = reads() - before
            for j, body in enumerate(items, 1):
                before = reads()
                issue, r, _ = send(a.port, body, timeout=180)
                elapsed = t() - start
                r.update(
                    index=j,
                    trial=i,
                    mode=action,
                    read_bytes=reads() - before,
                    restore_ms=restore_ms,
                    slot_read_bytes=load_bytes,
                    issue_offset_ns=issue - start,
                    through_body_ns=elapsed,
                )
                print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                print(
                    i,
                    action,
                    j,
                    "cached",
                    r["cached_tokens"],
                    "output",
                    r["completion_tokens"],
                    "restore",
                    round(restore_ms),
                    "ms",
                    "TTFT+offset",
                    round((r["content_ns"][0] + issue - start) / 1e9, 3),
                    "finished",
                    round(elapsed / 1e9, 3),
                    "IOMB",
                    round(r["read_bytes"] / 1e6, 2),
                    r["text_sha256"][:10],
                    flush=True,
                )
                if (
                    r["prompt_tokens"] != 132227
                    or r["cached_tokens"] < 131072
                    or r["completion_tokens"] != [63, 44][j - 1]
                    or r["events"] != r["completion_tokens"]
                ):
                    raise ValueError("Branch lengths changed")
    idle(a.port)


if __name__ == "__main__":
    run()
