"""Summarize one muPTI recording. Keep zero-timestamp copies out of duration estimates."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from agent_frames import extract
from read_trace import read_cpu, read_gpu


def count_undated(path, bad):
    by_direction = Counter()
    sizes = Counter()
    if bad and set(bad) != {1}:
        raise ValueError("invalid non-copy timestamps")
    if bad:
        with path.open() as f:
            for line in f:
                p = line.rstrip().split("\t")
                start, end = int(p[1]), int(p[2])
                if 0 < start < end:
                    continue
                if (p[0] != "1" or start != 0 or end != 0 or p[7] != "copy"
                        or p[5] not in ("1", "2") or int(p[6]) <= 0):
                    raise ValueError("invalid activity other than an undated transfer")
                by_direction[p[5]] += 1
                sizes[p[5]] += int(p[6])
        if sum(by_direction.values()) != bad[1]:
            raise ValueError("inconsistent undated count")
    return dict(undated_copies=dict(by_direction), undated_bytes=dict(sizes))


def convert(prefix, status):
    frames = read_cpu(prefix.with_suffix(".cpu.tsv"))
    path = prefix.with_suffix(".gpu.tsv")
    events, bad = read_gpu(path)
    info = count_undated(path, bad)
    info.update(valid_records=len(events), by_kind=dict(Counter(e.kind for e in events)))
    m = re.fullmatch(r"muPTI records=(\d+) dropped=0 errors=0", status)
    if not m or int(m[1]) != len(events)+sum(bad.values()):
        raise ValueError("missing or incomplete activity records")
    info["status"] = status
    rows = list(extract(frames, events))
    extra = {"hc": "DSV4_HC_POST", "repeat": "REPEAT", "head": "output.weight"}
    for row, frame in zip(rows, frames):
        for key, label in extra.items():
            row[key+"_ns"] = sum(b-a for a, b, name in frame.ranges if name == label)
    return rows, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=16)
    p.add_argument("--pairs", type=int, default=3)
    args = p.parse_args()
    if min(args.first, args.pairs) <= 0:
        p.error("supply positive indices")
    args.out.mkdir(parents=True)
    metadata = {}
    for n in range(args.first, args.first+2*args.pairs, 2):
        lines = (args.raw/f"status-{n}.log").read_text().splitlines()
        if len(lines) != 2:
            raise ValueError("two recordings required")
        for i, status in enumerate(lines, n):
            records, metadata[i] = convert(args.raw/f"run-{i}", status)
            with (args.out/f"{i}.csv").open("x", newline="") as f:
                w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator=chr(10))
                w.writeheader()
                w.writerows(records)
    (args.out/"capture.json").write_text(json.dumps(metadata, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
