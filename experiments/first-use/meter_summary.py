"""Aggregate worker-zero graph spans into fixed categories. No token IDs or wall clocks."""

from pathlib import Path
import argparse
import collections
import csv
import json
import struct
import sys

HEADER = struct.Struct("<9Q")
NODE = struct.Struct("<2Q10i56s")
CATEGORIES = (
    "gate_up",
    "down",
    "output_ab",
    "query",
    "flash",
    "shared",
    "kv",
    "router",
    "other",
)


def read_graphs(path):
    with path.open("rb") as f:
        while block := f.read(HEADER.size):
            if len(block) != HEADER.size:
                raise ValueError("short graph header")
            key, request, number, lo, hi, n, size, minor, major = HEADER.unpack(block)
            if key != 0xAFE20AFE or size != NODE.size or hi < lo or n > 100000:
                raise ValueError("bad graph header")
            data = f.read(n * size)
            if len(data) != n * size:
                raise ValueError("short graph")
            prev = lo
            target = draft = 0
            t = 0
            totals = collections.Counter()
            for (
                start,
                ns,
                op,
                x,
                y,
                z,
                k,
                rows,
                experts,
                fused,
                ty,
                idx,
                name,
            ) in NODE.iter_unpack(data):
                if not prev <= start <= start + ns <= hi:
                    raise ValueError("invalid node window")
                prev = start + ns
                name = name.rstrip(b"\0")
                if experts == 384:
                    target += 1
                    t = z
                if experts == 128:
                    draft += 1
                if b"ffn_gate_exps" in name or b"ffn_up_exps" in name:
                    totals["gate_up"] += ns
                elif b"ffn_down_exps" in name:
                    totals["down"] += ns
                elif b"attn_output_" in name:
                    totals["output_ab"] += ns
                elif b"attn_q_" in name:
                    totals["query"] += ns
                elif b"FLASH_ATTN" in name:
                    totals["flash"] += ns
                elif b"shexp" in name:
                    totals["shared"] += ns
                elif b"attn_kv" in name:
                    totals["kv"] += ns
                elif b"ffn_gate_inp" in name:
                    totals["router"] += ns
            totals["other"] = hi - lo - sum(totals.values())
            if target and draft:
                raise ValueError("unexpected mixed graph")
            kind = "target" if target else "draft" if draft else "other"
            yield request, kind, (t, hi - lo, minor, major, totals)


def summarize(path, receipts, epoch):
    graphs = collections.defaultdict(list)
    for request, kind, frame in read_graphs(path):
        graphs[request, kind].append(frame)
    for r in receipts:
        if r["workload"] not in {"d01", "d05", "d09"}:
            continue
        rid = 1000 * epoch + 10 * r["trial"] + r["index"]
        steps = r["completion_tokens"] - 1 - r["accepted"]
        targets = graphs[rid, "target"][-steps:]
        drafts = graphs[rid, "draft"]
        # The last verification can be a single target token with no draft.
        if (
            not 0 < steps == len(targets)
            or any(t < 1 or t > 6 for t, *_ in targets)
            or sum(t - 1 for t, *_ in targets) != r["draft_tokens"]
            or sum(t > 1 for t, *_ in targets) != len(drafts)
        ):
            raise ValueError("unexpected forward count or size")
        for kind, seq in [("target", targets), ("draft", drafts)]:
            for t in sorted(set(a[0] for a in seq)):
                g = [item for item in seq if item[0] == t]
                sub = collections.Counter()
                for frame in g:
                    sub.update(frame[-1])
                yield [
                    r["workload"],
                    kind,
                    t,
                    len(g),
                    *[sum(a[i] for a in g) for i in (1, 2, 3)],
                    *[sub[k] for k in CATEGORIES],
                ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("--epoch", type=int, default=10)
    a = p.parse_args()
    records = list(map(json.loads, a.receipts.read_text().splitlines()))
    rows = list(summarize(a.binary, records, a.epoch))
    if not rows:
        p.error("missing graph samples")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "workload",
            "graph",
            "positions",
            "graphs",
            "duration_ns",
            "minor",
            "major",
            *[k + "_ns" for k in CATEGORIES],
        ]
    )
    writer.writerows(rows)
