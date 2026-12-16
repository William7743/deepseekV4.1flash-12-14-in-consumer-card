"""Export a single attention interval to Trace Event JSON, using relative times only."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from read_trace import read_gpu, kernel


def slice_layer(prefix, graph, layer):
    # The bounds follow the model's Q-A projection through its linked output.
    rows = []
    with prefix.with_suffix('.cpu.tsv').open() as f:
        for line in f:
            v = line.rstrip().split(chr(9))
            if v[0] != 'N' or int(v[1]) != graph:
                continue
            if not rows and v[6] != f'blk.{layer}.attn_q_a.weight':
                continue
            rows.append((int(v[2]), int(v[3]), int(v[4]), v[5] if v[6] == '-' else v[6]))
            if v[6] == f'blk.{layer}.attn_output_a.weight':
                break
    if not rows or rows[-1][-1] != f'blk.{layer}.attn_output_a.weight':
        raise ValueError("missing attention projections")
    return rows


def timeline(rows, events):
    begin, end = rows[0][1], rows[-1][2]
    result = []

    def add(cat, name, lane, a, b, **args):
        result.append(dict(name=name, cat=cat, ph='X', pid=1, tid=lane,
                           ts=(a-begin)/1000, dur=(b-a)/1000, args=args))

    for index, a, b, name in rows:
        add('CPU', name, 1, a, b, node=index)
    # Some consecutive kernels have the same stream and timestamps.
    # Merge those records rather than allocating exclusive time to each.
    groups = defaultdict(list)
    ids = {}
    for e in events:
        if not (begin <= e.start < e.end <= end):
            continue
        if e.kind == 5:
            ids.setdefault(e.corr, len(ids)+1)
            add('Runtime', e.name.split('_v')[0], 2, e.start, e.end, correlation=ids[e.corr])
        elif e.kind in (3, 10, 1, 2):
            groups[e.lane, e.start, e.end].append(e)
    streams = {}
    for (stream, a, b), group in groups.items():
        streams.setdefault(stream, 3+len(streams))
        add('GPU', ' + '.join(kernel(e.name) for e in group), streams[stream], a, b,
            launches=len(group), correlations=','.join(str(ids.get(e.corr, '?')) for e in group))
    return sorted(result, key=lambda e: e['ts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--graph', type=int, default=8)
    parser.add_argument('--layer', type=int, default=2)
    args = parser.parse_args()
    rows = slice_layer(args.prefix, args.graph, args.layer)
    events, invalid = read_gpu(args.prefix.with_suffix('.gpu.tsv'))
    data = timeline(rows, events)
    args.output.write_text(json.dumps({'traceEvents': data}, separators=(',', ':')) + chr(10))
    print(len(data), 'events', len(rows), 'nodes', 'invalid input records', sum(invalid.values()))
