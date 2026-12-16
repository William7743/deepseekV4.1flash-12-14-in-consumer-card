"""Analyze a CPU marker file and a Moore Threads muPTI activity file on one nanosecond clock."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
from dataclasses import dataclass, field
import re
import statistics as st
from pathlib import Path

DEVICE = (1, 2, 3, 10)


@dataclass
class Event:
    kind: int
    start: int
    end: int
    lane: int
    corr: int
    code: int
    size: int
    name: str


@dataclass
class Frame:
    index: int
    nodes: int
    start: int
    end: int = 0
    ranges: list = field(default_factory=list)
    t: int = 0


def read_cpu(path):
    frames = []
    with path.open() as file:
        for line in file:
            p = line.rstrip().split('\t')
            if p[0] == 'G':
                f = Frame(*map(int, p[1:]))
                frames.append(f)
            elif p[0] == 'E':
                assert int(p[1]) == f.index
                f.end = int(p[2])
            elif p[0] == 'N':
                assert int(p[1]) == f.index
                name = re.sub(r'^blk\.\d+\.', '', p[6]) if p[6] != '-' else p[5]
                f.ranges.append((int(p[3]), int(p[4]), name))
                if name == 'attn_q_b.weight':
                    f.t = int(p[8])
            else:
                raise ValueError('unknown marker')
    if not frames or any(f.end <= f.start for f in frames):
        raise ValueError('missing graph end')
    if any(f.end > g.start for f, g in zip(frames, frames[1:])):
        raise ValueError('overlapping graphs')
    return frames


def read_gpu(path):
    events, invalid = [], Counter()
    with path.open() as file:
        for line in file:
            p = line.rstrip().split('\t')
            e = Event(*map(int, p[:7]), p[7])
            if e.start <= 0 or e.end <= e.start:
                invalid[e.kind] += 1
                continue
            events.append(e)
    return sorted(events, key=lambda e: e.start), invalid


def union_ns(intervals):
    end = total = 0
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def kernel(name):
    match = re.search(r'(stage_raw|mm_stage|tensor16|legacy|gemv16|s4_prepare_b|transform_small)', name)
    return match[1] if match else name.split('<')[0][:64]


def summarize(frames, events, width=3):
    # Full graph boundaries include CPU computation, synchronization and dispatch.
    # GPU and host intervals can overlap. Never add their durations together.
    keep = [f for f in frames if f.nodes == 4993 and f.t == width]
    if not keep:
        raise ValueError("no target decode graph found")
    starts = [e.start for e in events]
    per = []
    rows = Counter()
    gpu_kinds = Counter()
    gpu_counts = Counter()
    common = Counter()
    cnt = Counter()
    queues = []
    pos = 0
    for f in keep:
        while pos < len(events) and events[pos].end <= f.start:
            pos += 1
        ev = [e for e in events[pos:bisect_left(starts, f.end)] if e.end > f.start]
        def clipped(seq):
            return [(max(f.start, e.start), min(f.end, e.end)) for e in seq]
        gpu = [e for e in ev if e.kind in DEVICE]
        runtime = [e for e in ev if e.kind == 5]
        waits = [e for e in runtime if 'Synchronize' in e.name]
        submit = [e for e in runtime if 'Launch' in e.name]
        rt = {e.corr: e for e in submit}
        pairs = [(e, rt[e.corr]) for e in gpu if e.kind in (3, 10) and e.corr in rt]
        queues.extend(e.start - r.end for e, r in pairs)
        host = Counter()
        for a, b, name in f.ranges:
            host[name] += b-a
            rows[name] += b-a
        for e in gpu:
            tag = kernel(e.name)
            gpu_kinds[tag] += min(e.end, f.end) - max(f.start, e.start)
            gpu_counts[tag] += 1
        for e in runtime:
            common[e.name] += e.end-e.start
            cnt[e.name] += 1
        per.append(dict(graph=f.index, tokens=f.t, span_ns=f.end-f.start,
                        device_ns=union_ns(clipped(gpu)), sync_ns=union_ns(clipped(waits)),
                        launch_ns=union_ns(clipped(submit)), runtime_ns=union_ns(clipped(runtime)),
                        kernels=sum(e.kind in (3,10) for e in gpu), copies=sum(e.kind == 1 for e in gpu),
                        copy_bytes=sum(e.size for e in gpu if e.kind == 1), matched=len(pairs), waits=len(waits),
                        query_ns=host["indexer.attn_q_b.weight"], repeat_ns=host["REPEAT"],
                        convert_ns=host["CPY"], concat_ns=host["CONCAT"],
                        output_ns=host["attn_output_a.weight"], gate_ns=host["ffn_gate_exps.weight"],
                        down_ns=host["ffn_down_exps.weight"]))
    n = len(per)
    print("target graphs", n, "widths", Counter(f.t for f in keep))
    print("per-graph means (durations in ms)", {k.removesuffix("_ns"): round(st.mean(r[k] for r in per)/(1e6 if k.endswith('_ns') else 1),3)
                    for k in per[0] if k != 'graph'})
    print("device / graph (ms, count)", [(k, round(v/n/1e6,3), round(gpu_counts[k]/n,1)) for k,v in gpu_kinds.most_common(12)])
    print("runtime / graph (ms, count)", [(k, round(v/n/1e6,3), round(cnt[k]/n,1)) for k,v in common.most_common(8)])
    print("host / graph ms", [(k, round(v/n/1e6,3)) for k,v in rows.most_common(11)])
    if queues:
        print("launch end to kernel start median us", round(st.median(queues)/1e3,2), "matched", len(queues))
    return per, gpu_kinds, gpu_counts, rows, common, cnt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix', type=Path, help="Path without .cpu.tsv or .gpu.tsv")
    p.add_argument('--width', default=3, type=int, help="positions per target graph")
    p.add_argument('--skip-frames', type=int, default=0, help="ignore initial frames, e.g. 6 for coding prefill")
    p.add_argument('--csv', type=Path, help="output, one row per graph, integer nanoseconds")
    args = p.parse_args()
    frames = read_cpu(args.prefix.with_suffix('.cpu.tsv'))
    events, invalid = read_gpu(args.prefix.with_suffix('.gpu.tsv'))
    print("frames", Counter((f.nodes,f.t) for f in frames))
    print("valid", Counter(e.kind for e in events), "invalid", dict(invalid))
    if not 0 <= args.skip_frames < len(frames):
        p.error("invalid frame offset")
    rows, *_ = summarize(frames[args.skip_frames:], events, args.width)
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, rows[0].keys(), lineterminator=chr(10))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
