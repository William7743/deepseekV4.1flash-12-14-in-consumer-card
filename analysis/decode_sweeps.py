"""Crossover studies after the first clean decode build. Uses only public records."""
from collections import defaultdict
from statistics import mean, median
import csv
import math

from decode_followup import refs
from decode_tuning import DATA

D = DATA / 'decode' / 'sweeps'
WORKERS = [0, 1, 2, 3, 3, 2, 1, 0, 2, 3, 0, 1, 1, 0, 3, 2]
STAGING = [0, 1, 2, 3, 7, 15, 15, 7, 3, 2, 1, 0, 3, 7, 15, 0, 1, 2, 2, 1, 0, 15, 7, 3]
TRIALS = {
    'workers': (WORKERS, [0, 1, 2, 3, 3, 0], [0, 3, 0, 3]),
    'staging': (STAGING, [0, 3, 0, 15, 16, 31, 16, 31, 0, 15], [0, 15, 0, 15])
}


def read(name):
    with (D / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def pairs(name):
    order, warm_x, warm_code = TRIALS[name]
    count = len(set(order))
    expected = []
    i = 0
    for warm, tasks in [(warm_x, ['X', 'Y']), (warm_code, ['intervals'])]:
        for j, mode in enumerate(warm + order):
            i += 1
            block = (j - len(warm)) // count
            expected.extend((i, mode, task, block) for task in tasks)
    data = read(name)
    if len(data) != len(expected):
        raise ValueError('incomplete client run')
    ref = refs()
    blocks = defaultdict(dict)
    for row, (i, mode, task, block) in zip(data, expected):
        if (int(row['round']), int(row['mode']), row['task']) != (i, mode, task):
            raise ValueError('changed order')
        if any(row[k] != str(ref[task][k]) for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens',
                                                     'draft_tokens', 'accepted', 'output_sha256')):
            raise ValueError('changed reply or proposal counts')
        times = [float(row[k]) for k in ('ttft_ms', 'decode_ms')]
        if not all(math.isfinite(x) and x > 0 for x in times) or int(row['read_bytes']) < 0:
            raise ValueError('bad measurement')
        if block >= 0:
            tpot = times[1]/(int(row['completion_tokens'])-1)
            blocks[task, block][mode] = (tpot, int(row['read_bytes']))
    if len(blocks) != 12 or any(set(k) != set(order) for k in blocks.values()):
        raise ValueError('not one sample per task, block and mode')
    return blocks


def summary(blocks):
    for probe, tasks in [('short', ['X', 'Y']), ('code', ['intervals'])]:
        windows = [v for (task, block), v in blocks.items() if task in tasks]
        for mode in sorted(windows[0]):
            t = [w[mode][0] for w in windows]
            changes = [w[mode][0] - w[0][0] for w in windows]
            yield probe, mode, {
                'n': len(t), 'median_ms': median(t), 'median_tps': median(1000/x for x in t),
                'delta_ms': median(changes), 'wins': sum(x < 0 for x in changes),
                'read_bytes': sum(w[mode][1] for w in windows)
            }


def synthetic():
    results = {}
    for name in ['expert-writes', 'projection-input']:
        expert = name == 'expert-writes'
        groups = defaultdict(dict)
        for r in read(name):
            n = int(r['routes' if expert else 'positions'])
            size = int(r['input']) if expert else 0
            dims = {5120: 2304, 2304: 5120, 0: 5120}
            if (int(r['mismatches']) or int(r['elements']) != n*dims[size] or
                    (expert and int(r['output']) != dims[size])):
                raise ValueError('changed kernel results')
            key = (int(r['mode']), size, n)
            value = float(r['median_us'])
            if not math.isfinite(value) or value <= 0 or r['direction'] in groups[key]:
                raise ValueError('invalid median or duplicate direction')
            groups[key][r['direction']] = value
        widths = [1, 3, 6, 9, 11, 12, 18, 21, 32, 36] if expert else range(1, 7)
        keys = {(mode, k, n) for mode in range(4 if expert else 8)
                for k in ([2304, 5120] if expert else [0]) for n in widths}
        if set(groups) != keys or any(set(x) != {'forward', 'reverse'} for x in groups.values()):
            raise ValueError('missing kernel checks')
        results[name] = {k: mean(x.values()) for k, x in groups.items()}
    return results


if __name__ == '__main__':
    stats = synthetic()
    for name, size, n in [('projection-input', 0, 3), ('expert-writes', 2304, 12),
                          ('expert-writes', 5120, 18)]:
        print(name, size, n, 'mean of two medians in us',
              {m: round(v, 2) for (m, k, width), v in stats[name].items() if k == size and n == width})
    for experiment in TRIALS:
        for workload, mode, values in summary(pairs(experiment)):
            print(experiment, workload, mode, ' '.join(f'{k}={v:.3f}' for k, v in values.items()))
