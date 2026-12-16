"""Check the single-slot muPTI records without the GPU, model or profiler."""
from pathlib import Path
from statistics import mean, median
import csv
import json

DATA = Path(__file__).resolve().parents[1] / "measurements"
D = DATA / "mupti"


def records(name):
    with (D / name).open() as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def verify():
    captures = records('captures.csv')
    assert [r['run'] for r in captures] == [1, 2, 3, 4]
    refs = {x['task']: x for x in map(json.loads, (DATA / 'tensor/live-repeat.jsonl').read_text().splitlines())}
    with (D / 'checks.csv').open() as f:
        checks = list(csv.DictReader(f))
    assert [(int(r['run']), r['task']) for r in checks] == [(n, t) for n in range(1, 5) for t in 'XY']
    for sample in checks:
        ref = refs[sample['task']]
        assert all(sample[k] == str(ref[k]) for k in ('output_sha256', 'draft_tokens', 'accepted',
                                                       'cached_tokens', 'prompt_tokens', 'completion_tokens'))
        assert int(sample['read_total_bytes']) == 0
    results = []
    for c in captures:
        run = c['run']
        assert not any(c[k] for k in ['dropped', 'errors', 'invalid'])
        assert c['records'] == sum(c[k] for k in ['runtime', 'kernels', 'sync', 'copies'])
        rows = records(f'trace-{run}.csv')
        query = records(f'query-{run}.csv')
        assert len(rows) == len(query) == c['target_graphs'] == 27
        assert len({r['graph'] for r in rows}) == len(rows)
        per_op = []
        for r, q in zip(rows, query):
            assert r['graph'] == q['graph'] and r['tokens'] == 3
            assert r['matched'] == r['kernels'] and min(r.values()) >= 0
            assert r['span_ns'] >= max(r['runtime_ns'], r['device_ns'])
            assert r['runtime_ns'] >= r['sync_ns'] + r['launch_ns']
            ns = [v for k, v in q.items() if k.startswith('layer')]
            assert len(ns) == 8 and sum(ns) == r['query_ns']
            per_op.extend(ns)
        assert len(per_op) == 216
        layer = json.loads((D / f'layer-{run}.json').read_text())['traceEvents']
        assert all(e['ph'] == 'X' and e['ts'] >= 0 and e['dur'] > 0 for e in layer)
        assert {e['cat'] for e in layer} == {'CPU', 'GPU', 'Runtime'}
        assert sum(e['name'].endswith('.indexer.attn_q_b.weight') for e in layer) == 1
        assert any(e['name'] == 'FLASH_ATTN_EXT' for e in layer)
        avg = {k: mean(r[k] for r in rows) for k in rows[0]}
        avg['movement_ns'] = sum(avg[k] for k in ['repeat_ns', 'convert_ns', 'concat_ns'])
        avg['median_query_us'] = median(per_op) / 1000
        results.append(avg)
    return results


if __name__ == '__main__':
    for i, avg in enumerate(verify(), 1):
        keys = ('kernels', 'waits', 'median_query_us', 'span_ns', 'device_ns', 'sync_ns', 'query_ns',
                'repeat_ns', 'convert_ns', 'concat_ns', 'movement_ns')
        print(i, ' '.join(f'{k.removesuffix("_ns")}_ms={avg[k]/1e6:.3f}' if k.endswith('_ns')
                          else f'{k}={avg[k]:.2f}' for k in keys))
