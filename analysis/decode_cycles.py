"""Audit all DSpark cycles after prefill, including a shortened final verification."""
from statistics import mean

from decode_graphs import coding
from mupti_summary import records

PARTS = ('experts', 'query', 'output_ab', 'attention', 'rest')


def budget(run, row):
    rows = records(f'cycles-{run}.csv')
    elapsed = (row['timestamps_relative_s'][-1] - row['timestamps_relative_s'][0])*1000
    count = len(rows)
    tokens = row['completion_tokens']-1
    if count != tokens-row['accepted'] or count < 1:
        raise ValueError('expected one target output per cycle plus accepted proposals')
    if sum(r['target_positions']-1 for r in rows) != row['draft_tokens']:
        raise ValueError('inconsistent proposal count')
    if [r['graph'] for r in rows] != [8+3*i for i in range(count)]:
        raise ValueError('unmatched cycle indices')
    for r in rows:
        if not 2 <= r['target_positions'] <= r['draft_positions'] + 1:
            raise ValueError('invalid verification width')
        if r['target_ns'] != sum(r[k+'_ns'] for k in PARTS) or min(r.values()) < 0:
            raise ValueError('overlapping or missing host intervals')
    ms = {k: mean(r[k+'_ns'] for r in rows)/1e6 for k in ('draft', 'target', 'features')+PARTS}
    ms['graph_total'] = ms['draft']+ms['target']+ms['features']
    ms['observed'] = elapsed/count
    ms['budget'] = tokens*1000/(70*count)
    return dict(cycles=count, accepted=row['accepted'], proposed=row['draft_tokens'],
                tokens_per_cycle=tokens/count, **ms)


def check_coding():
    for row in coding():
        run = row['capture']
        if run:
            selected = {r['graph']: r for r in records(f'trace-{run}.csv')}
            full = records(f'cycles-{run}.csv')
            for r in full:
                if r['target_positions'] == 3:
                    old = selected.pop(r['graph'])
                    if (old['span_ns'] != r['target_ns'] or old['gate_ns']+old['down_ns'] != r['experts_ns']
                            or old['output_ns'] != r['output_ab_ns']):
                        raise ValueError('cycle differs from per-graph trace')
            if selected:
                raise ValueError('unmatched width-three graph')
            yield run, budget(run, row)


if __name__ == '__main__':
    for run, b in check_coding():
        print(run, ' '.join(f'{k}={v:.3f}' for k, v in b.items()))
