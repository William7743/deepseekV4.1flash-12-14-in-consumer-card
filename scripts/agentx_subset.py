#!/usr/bin/env python3
"""Select the first two outer requests of each public session."""

import argparse
import hashlib
import json
from pathlib import Path

SESSIONS = {
    "61c4d4d16f2ff84b31dc5970560c55d07dc7",
    "7ff48bb238572dba164f441fc274d0cb6e52",
}
SOURCE_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="uncompressed traces.jsonl")
    p.add_argument("dest", type=Path, help="new directory for the two excerpts")
    args = p.parse_args()
    found = {}
    digest = hashlib.sha256()
    with args.trace.open("rb") as f:
        for line in f:
            digest.update(line)
            trace = json.loads(line)
            sid = trace["id"]
            if sid in SESSIONS:
                trace["requests"] = trace["requests"][:2]
                found[sid] = trace
    if digest.hexdigest() != SOURCE_SHA256 or set(found) != SESSIONS:
        raise SystemExit("Unexpected corpus or missing sessions")
    args.dest.mkdir(parents=True, exist_ok=False)
    for sid, trace in found.items():
        (args.dest / (sid + ".json")).write_text(
            json.dumps(trace, ensure_ascii=False), encoding="utf8"
        )
        print(sid, [(t["in"], t["out"]) for t in trace["requests"]])


if __name__ == "__main__":
    main()
