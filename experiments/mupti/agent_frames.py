"""Aggregate one AgentX pair by host graph, preserving the first prompt's mixed widths."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
from pathlib import Path
from read_trace import read_cpu, read_gpu, union_ns, DEVICE

GROUPS = dict(gate='ffn_gate_exps.weight', up='ffn_up_exps.weight', down='ffn_down_exps.weight',
              query='attn_q_b.weight', a='attn_output_a.weight', b='attn_output_b.weight',
              attention='FLASH_ATTN_EXT')


def extract(frames, events):
    starts = [e.start for e in events]
    for f in frames:
        stats = Counter()
        last = f.start
        for a, b, label in f.ranges:
            if not last <= a <= b <= f.end:
                raise ValueError('unmatched node')
            stats[label] += b-a
            last = b
        # Include only intervals beginning within each graph and clip to the end.
        inner = events[bisect_left(starts, f.start):bisect_left(starts, f.end)]
        def cover(ev):
            return union_ns((e.start, min(f.end, e.end)) for e in ev)
        device = [e for e in inner if e.kind in DEVICE]
        sync = [e for e in inner if e.kind == 5 and 'Synchronize' in e.name]
        yield dict(graph=f.index, nodes=f.nodes, last_query_positions=f.t,
                   begin_ns=f.start-frames[0].start, span_ns=f.end-f.start,
                   **{key+'_ns': stats[name] for key, name in GROUPS.items()},
                   device_ns=cover(device), sync_ns=cover(sync), waits=len(sync),
                   kernels=sum(1 for e in device if e.kind in (3, 10)),
                   copies=sum(1 for e in device if e.kind == 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    frames = read_cpu(args.prefix.with_suffix('.cpu.tsv'))
    events, bad = read_gpu(args.prefix.with_suffix('.gpu.tsv'))
    if bad:
        raise ValueError('unexpected invalid activity')
    print('events', len(events), Counter(e.kind for e in events))
    rows = list(extract(frames, events))
    with args.out.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'graphs')
