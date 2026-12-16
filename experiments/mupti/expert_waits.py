"""Report host waits within expert projections in same-clock muPTI recordings."""
import argparse
from bisect import bisect_left
import csv
from pathlib import Path
from read_trace import read_cpu, read_gpu, union_ns


def examine(frames, events, width):
    starts = [e.start for e in events]
    for frame in frames:
        if frame.nodes != 4993 or frame.t != width:
            continue
        rows = dict(graph=frame.index, host_ns=0, intervals=0, synchronizes=0, sync_ns=0,
                    launches=0, kernels=0, kernel_ns=0, paired_intervals=0)
        for a, b, name in frame.ranges:
            if name not in ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight'):
                continue
            inner = events[bisect_left(starts, a):bisect_left(starts, b)]
            waits = [(e.start, min(e.end, b)) for e in inner if e.kind == 5 and 'Synchronize' in e.name]
            kernels = [(e.start, min(e.end, b)) for e in inner if e.kind in (3, 10) and 'tensor16' in e.name]
            rows['host_ns'] += b-a
            rows['intervals'] += 1
            rows['synchronizes'] += len(waits)
            rows['sync_ns'] += union_ns(waits)
            rows['launches'] += sum(e.kind == 5 and 'Launch' in e.name for e in inner)
            rows['kernels'] += len(kernels)
            rows['kernel_ns'] += union_ns(kernels)
            rows['paired_intervals'] += int(bool(kernels and waits))
        yield rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--width', type=int, required=True)
    args = p.parse_args()
    frames = read_cpu(args.prefix.with_suffix('.cpu.tsv'))
    events, bad = read_gpu(args.prefix.with_suffix('.gpu.tsv'))
    if bad:
        raise ValueError('invalid activity record')
    rows = list(examine(frames[6:], events, args.width))
    if not rows:
        raise ValueError('no matching graphs')
    with args.output.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'mean ms or count', {k.replace('_ns', '_ms'): round(sum(r[k] for r in rows)/len(rows)/(1e6 if k.endswith('_ns') else 1), 3)
                      for k in list(rows[0])[1:]})
