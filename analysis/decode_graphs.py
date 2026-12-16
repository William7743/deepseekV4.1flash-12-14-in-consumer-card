"""Audit the MUSA Graph crossover and the separate cold/warm muPTI pair."""
from statistics import mean
from decode_followup import D, refs, sweep, show_pairs
from decode_tuning import load, summarize, verify
from mupti_summary import records


def coding():
    data = load(D / 'graph-code.jsonl')
    reference = refs()
    verify(data, reference)
    order = [0, 0, 0, 0, 7, 0, 0, 7, 0, 7, 7, 0, 7, 0, 0, 7]
    if [r['graph'] for r in data] != order:
        raise ValueError('unexpected graph sequence')
    for i, r in enumerate(data, 1):
        capture = {1: 5, 3: 6}.get(i, 0)
        phase = 'trace' if capture else 'drain' if i <= 4 else 'test'
        if (r['task'], r['round'], r['capture'], r['phase']) != ('intervals', i, capture, phase):
            raise ValueError('trial order or phase changed')
        if any(r[k] != reference['intervals'][k] for k in ('accepted', 'draft_tokens')):
            raise ValueError('changed draft path')
    return data


def traces():
    captures = records('coding.csv')
    assert [c['run'] for c in captures] == [5, 6]
    signatures = []
    result = []
    for c in captures:
        assert c['records'] == sum(c[k] for k in ['runtime', 'kernels', 'sync', 'copies'])
        assert not any(c[k] for k in ['dropped', 'errors', 'invalid'])
        rows = records('trace-%d.csv' % c['run'])
        assert len(rows) == c['target_graphs'] == len({r['graph'] for r in rows}) == 50
        signatures.append([(r['graph'], r['kernels'], r['waits']) for r in rows])
        for r in rows:
            assert r['tokens'] == 3 and r['kernels'] == r['matched'] and min(r.values()) >= 0
            assert r['span_ns'] >= max(r['runtime_ns'], r['device_ns'], r['gate_ns'] + r['down_ns'])
            assert r['runtime_ns'] >= r['sync_ns'] + r['launch_ns']
        means = {k[:-3]: mean(r[k] for r in rows)/1e6 for k in rows[0] if k.endswith('_ns')}
        means['experts'] = means['gate'] + means['down']
        result.append(means)
    assert signatures[0] == signatures[1]
    return result


def short():
    pairs = sweep(D / 'graphs.csv', 28)
    order = (0, 7, 7, 0, 0, 1, 2, 4, 7, 7, 4, 2, 1, 0, 8, 16, 24, 0, 0, 24, 16, 8, 1, 7, 0, 7, 1, 0)
    if [k for k, v in pairs] != [(m, 60, 67) for m in order]:
        raise ValueError('graph sweep order or placement changed')
    return pairs[4:]


if __name__ == '__main__':
    data = coding()
    for run, avg in enumerate(traces(), 5):
        row = next(r for r in data if r['capture'] == run)
        print('capture', run, 'decode GB', row['read_decode_bytes']/1e9,
              ' '.join(f'{k}={avg[k]:.3f} ms' for k in ('gate', 'down', 'experts', 'span', 'sync', 'device')))
    print('X/Y pairs')
    show_pairs(short())
    for mode in (0, 7):
        rows = [r for r in data if r['phase'] == 'test' and r['graph'] == mode]
        print('coding', mode, ' '.join(f'{k}={v:.3f}' for k, v in summarize(rows).items()))
