"""Export only dispatch and release counters from a local llama-server log."""
import argparse
import json
import os
from pathlib import Path
import re

PATTERN = re.compile(
    r"^([0-9.]+) I slot +(?:launch_slot_|release): id +0 \| task (\d+) \| "
    r"(processing task, is_child = 0|stop processing: n_tokens = (\d+), truncated = (\d+))"
)


def micros(text):
    fields = list(map(int, text.split(".")))
    if len(fields) not in (4, 5):
        raise ValueError("unexpected timestamp")
    minutes, seconds, ms, us = fields[-4:]
    if len(fields) == 5:
        minutes += 60 * fields[0]
    if seconds >= 60 or max(ms, us) >= 1000:
        raise ValueError("invalid timestamp")
    return ((60 * minutes + seconds)*1000 + ms)*1000 + us


def extract(lines, count=3):
    results = []
    active = origin = None
    for line in lines:
        record = PATTERN.match(line)
        if not record:
            continue
        t = micros(record[1])
        task = int(record[2])
        if origin is None:
            origin = t
        t -= origin
        if record[4] is None:
            if active is not None or (results and t < results[-1]["release_us"]):
                raise ValueError("overlapping dispatches in a single slot")
            active = task, t
        else:
            if active is None or active[0] != task or active[1] >= t or int(record[5]):
                raise ValueError("missing dispatch or truncated response")
            results.append(dict(dispatch_us=active[1], release_us=t, slot_tokens=int(record[4])))
            active = None
            if len(results) == count:
                return results
    raise ValueError("incomplete log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=3)
    args = p.parse_args()
    os.umask(0o077)
    with args.log.open(errors="replace") as f:
        data = extract(f, args.count)
    with args.out.open("x") as f:
        for row in data:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
