"""Verify streamed AgentX request latency, including arrival offsets and the final read."""
import json
import math
from statistics import median
from decode_tuning import DATA, load
from mupti_summary import records

D = DATA / 'agent-ttot'


def timing(row):
    events = row['content_ns']
    if (len(events) != row['events'] or not events or events != sorted(events)
            or not 0 < events[0] <= events[-1] <= row['done_ns'] <= row['total_ns']
            or row['offset_ns'] < 0 or not 0 <= row.get('headers_ns',0) <= events[0]):
        raise ValueError('bad client timestamps')
    if (not 0 <= row['cached_tokens'] <= row['prompt_tokens']
            or row['completion_tokens'] <= 0 or (row['read_bytes'] is not None and row['read_bytes'] < 0)):
        raise ValueError('invalid cache or usage counters')
    if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ['predicted_ms', 'prompt_ms']):
        raise ValueError('invalid model timing')
    return dict(ttft=events[0]*1e-9, content=(events[-1]-events[0])*1e-9,
                drain=(row['total_ns']-events[-1])*1e-9, ttot=row['total_ns']*1e-9)


def span(rows):
    if not rows or min(r['offset_ns'] for r in rows) != 0:
        raise ValueError('missing arrival origin')
    return max(r['offset_ns']+r['total_ns'] for r in rows)*1e-9


def pairs(profile, label):
    rows = load(D/profile/(label+'.jsonl'))
    ref = json.loads((DATA / 'tensor/agentx-engram.json').read_text())['candidate']['samples']
    if [r['index'] for r in rows] != [0, 1, 2]:
        raise ValueError('missing request')
    want_cache = [0, 1, 395] if label == 'direct' or profile == 'profiler' else [458, 395, 395]
    if label == 'trace' and profile == 'standard':
        want_cache = [1, 1, 395]
    if [r['cached_tokens'] for r in rows] != want_cache:
        raise ValueError('cache state differs')
    for i, (r, expected) in enumerate(zip(rows, ref)):
        timing(r)
        if (r['payload_sha256'] != expected['payload_sha256'] or
                r['prompt_tokens'] != expected['usage_prompt_tokens'] or
                r['completion_tokens'] != expected['usage_completion_tokens'] or
                r['events'] != r['completion_tokens']):
            raise ValueError('changed payload or stream length')
        same = (r['text_sha256'] == expected['text_sha256'])
        if r['matched'] != same or same != (i == 0 or profile != 'standard'):
            raise ValueError('unexpected text digest')
    warm, first, second = rows
    if (warm['offset_ns'] or first['offset_ns'] or not 45e6 < second['offset_ns'] < 65e6
            or first['read_bytes'] is not None or second['read_bytes'] is None):
        raise ValueError('wrong pair boundary')
    return dict(warmup=timing(warm)['ttot'], first=timing(first)['ttot'], second=timing(second)['ttot'],
                first_ttft=timing(first)['ttft'], second_ttft=timing(second)['ttft'], pair=span(rows[1:]),
                read_gb=second['read_bytes']/1e9, setup_gb=warm['read_bytes']/1e9)


def snapshots():
    for profile in ('wide', 'decode'):
        yield profile, 'first', pairs(profile, 'direct')
        repeated = [pairs(profile, f'reuse-{n}') for n in range(1, 4)]
        yield profile, 'reuse', {key: median(x[key] for x in repeated) for key in repeated[0]}


def graphs(n):
    rows = records(f'agent-{n}.csv')
    if [r['graph'] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError('wrong order')
    prior = 0
    for r in rows:
        span_ns = r['span_ns']
        if (min(r.values()) < 0 or not span_ns or r['begin_ns'] < prior or
                max(r['device_ns'], r['sync_ns']) > span_ns or
                sum(r[k+'_ns'] for k in ('gate', 'up', 'down', 'query', 'a', 'b', 'attention')) > span_ns):
            raise ValueError('invalid host intervals')
        prior = r['begin_ns']+span_ns
    return rows


def prefill(number, indices):
    rows = graphs(number)
    pick = [rows[i-1] for i in indices]
    def seconds(*keys):
        return sum(r[key+'_ns'] for r in pick for key in keys)/1e9

    return dict(graphs=len(pick), wall=seconds('span'), experts=seconds('gate', 'up', 'down'),
                attention=seconds('attention'), projections=seconds('query', 'a', 'b'),
                device=seconds('device'))


def diagnostic():
    rows = load(D/'profiler/2048.jsonl')
    tail = load(D/'profiler/2048-tail.jsonl')
    for group, mode, cache in [(rows, 'serial', [1, 2048, 2048]), (tail, 'tail', [2115, 2115])]:
        if ([r['index'] for r in group] != [282, 283, 284][-len(cache):] or
                [r['cached_tokens'] for r in group] != cache or
                [r['completion_tokens'] for r in group] != [28, 63, 44][-len(cache):] or
                any(r['timing'] != mode or r['source_tokens']+4 != r['prompt_tokens'] for r in group)):
            raise ValueError('wrong replay')
        for r in group:
            timing(r)
        for a, b in zip(group, group[1:]):
            if b['offset_ns'] < a['offset_ns']+a['total_ns']:
                raise ValueError('concurrent calls')
    if any(a['payload_sha256'] != b['payload_sha256'] for a,b in zip(rows[1:], tail)):
        raise ValueError('different prompt')
    return [a['text_sha256'] == b['text_sha256'] for a,b in zip(rows[1:], tail)]


if __name__ == '__main__':
    for profile, label, stats in snapshots():
        print(profile, label, ' '.join(f'{k}={v:.4f}' for k,v in stats.items()))
    for label in ['trace', 'plain']:
        print('different text', label, pairs('standard', label)['pair'])
    print('wide with profiler', pairs('profiler', 'trace'))
    print('tail text matches', diagnostic())
    for n, ids in [(10, [1]), (11, [1]), (12, [1, 2]), (12, [3, 5]), (12, [47]), (12, [137, 139])]:
        print(n, ids, ' '.join(f'{k}={v:.4f}' for k, v in prefill(n, ids).items()))
