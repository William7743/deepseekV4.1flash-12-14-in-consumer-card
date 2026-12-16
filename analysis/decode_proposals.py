"""Audit new DSpark limits on the single-user build and align three muPTI traces."""
from statistics import median, mean
from collections import defaultdict
from decode_cycles import budget
from decode_tuning import DATA, load, verify, summarize
from decode_followup import refs
from mupti_summary import records

D = DATA / 'decode' / 'proposals'
PANEL = (2, 3, 4, 11, 12, 14)
ORDER = PANEL + PANEL[::-1] + PANEL[3:] + PANEL[:3] + PANEL[2::-1] + PANEL[:2:-1]
SCAN = (1, 2, 3, 4, 5, 5, 4, 3, 2, 1)
SECTIONS = {
    'explore': (1, (2,)*4 + SCAN + (2,)*3 + SCAN),
    'coding': (28, (2, 2, 3, 3, 4, 4, 11, 12, 14) + ORDER),
    'short': (61, (2, 4, 11, 12, 14, 3) + ORDER),
}


def samples(name):
    start, order = SECTIONS[name]
    rows = load(D / (name + '.jsonl'))
    expected = [(i, m, task) for i, m in enumerate(order, start)
                for task in ('XY' if i < 15 or i > 60 else ['intervals'])]
    if [(r['round'], r['mode'], r['task']) for r in rows] != expected:
        raise ValueError('incomplete panel or unexpected sequence')
    reference = refs()
    verify(rows, reference)
    counts = defaultdict(set)
    for r in rows:
        key = r['task'], r['mode']
        counts[key].add((r['accepted'], r['draft_tokens']))
        if r['mode'] == 2 and any(r[k] != reference[r['task']][k] for k in ('accepted', 'draft_tokens')):
            raise ValueError('changed two-proposal control')
    if any(len(x) != 1 for x in counts.values()):
        raise ValueError('inconsistent speculative counters')
    return rows


def panel(name):
    first = {'coding': 37, 'short': 67}[name]
    rows = [r for r in samples(name) if r['round'] >= first]
    control = {((r['round']-first)//6, r['task']): summarize([r])['tpot_ms']
               for r in rows if r['mode'] == 2}
    for mode in PANEL:
        group = [r for r in rows if r['mode'] == mode]
        diff = [summarize([r])['tpot_ms'] - control[(r['round']-first)//6, r['task']] for r in group]
        yield mode, dict(**summarize(group), wins=sum(v < 0 for v in diff), delta_ms=median(diff),
                         accepted=sum(r['accepted'] for r in group)//4,
                         proposed=sum(r['draft_tokens'] for r in group)//4)


def traces():
    rows = {r['round']: r for r in samples('coding')}
    runs = records('proposals.csv')
    if [(r['run'], r['request'], r['cap']) for r in runs] != [(7, 28, 2), (8, 30, 3), (9, 32, 4)]:
        raise ValueError('missing profile')
    for c in runs:
        run, cap = c['run'], c['cap']
        if any(c[k] for k in ('invalid', 'dropped', 'errors')) or (
                sum(c[k] for k in ('runtime', 'kernels', 'sync', 'copies')) != c['records']):
            raise ValueError('activity count mismatch')
        row = rows[c['request']]
        info = budget(run, row)
        if row['mode'] != cap:
            raise ValueError('changed draft cap')
        cycles = records(f'cycles-{run}.csv')
        complete = [r for r in cycles if r['target_positions'] == cap + 1]
        selected = records(f'trace-{run}.csv')
        if len(complete) != c['target_graphs'] or len(selected) != len(complete):
            raise ValueError('missing full verification')
        for step, trace in zip(complete, selected):
            if (trace['graph'] != step['graph'] or step['target_ns'] != trace['span_ns'] or
                    trace['gate_ns'] + trace['down_ns'] != step['experts_ns'] or
                    trace['tokens'] != cap+1 or trace['output_ns'] != step['output_ab_ns']):
                raise ValueError('graph does not match cycle')
            if (min(trace.values()) < 0 or trace['kernels'] != trace['matched'] or
                    max(trace['runtime_ns'], trace['device_ns']) > trace['span_ns'] or
                    trace['launch_ns'] + trace['sync_ns'] > trace['runtime_ns']):
                raise ValueError('invalid runtime or kernel interval')
        waits = records(f'expert-waits-{run}.csv')
        if len(waits) != len(complete):
            raise ValueError('missing expert steps')
        for w, step in zip(waits, complete):
            if (min(w.values()) < 0 or step['graph'] != w['graph'] or w['intervals'] != 80 or
                    w['host_ns'] != step['experts_ns'] or w['kernels'] != w['synchronizes'] or
                    w['paired_intervals'] > 80 or max(w['sync_ns'], w['kernel_ns']) > w['host_ns']):
                raise ValueError('expert intervals do not match')
        yield run, dict(**info, full=len(selected), full_submit_ms=mean(r['launch_ns'] for r in selected)/1e6,
                        full_expert_ms=mean(w['host_ns'] for w in waits)/1e6,
                        expert_wait_ms=mean(w['sync_ns'] for w in waits)/1e6,
                        expert_kernel_ms=mean(w['kernel_ns'] for w in waits)/1e6)


if __name__ == '__main__':
    samples('explore')
    for name in ('coding', 'short'):
        for mode, stats in panel(name):
            print(name, mode, ' '.join(f'{k}={v:.4f}' for k, v in stats.items()))
    for n, vals in traces():
        print('muPTI', n, ' '.join(f'{k}={v:.3f}' for k, v in vals.items()))
