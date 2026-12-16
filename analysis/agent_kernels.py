"""Audit full HTTP latencies, matching answers and isolated CPU/GPU experiments."""
import csv
import math
from statistics import median
from agent_ttot import D, span, timing
from decode_tuning import load

TRACE = '82cba15c64ba6bf065188e845a44f3a0815d'
STAGES = {282: (0, 28), 283: (128, 63), 284: (128, 44)}
MODES = {'serial': [282, 283, 284], 'first': [282], 'tail': [283, 284], 'arrival': [282, 283, 284]}


def check(rows, length, mode, cached=None):
    if [r['index'] for r in rows] != MODES[mode]:
        raise ValueError('wrong sequence')
    if cached is not None and [r['cached_tokens'] for r in rows] != cached:
        raise ValueError('different prefix cache')
    if rows[0]['offset_ns'] != 0:
        raise ValueError('wrong origin')
    end = 0
    for r in rows:
        timing(r)
        delta, tokens = STAGES[r['index']]
        if (r['source_tokens'] != length+delta or r['completion_tokens'] != tokens
                or r['trace'] != TRACE or mode != r['timing']):
            raise ValueError('wrong replay')
        if (r['events'] != tokens or not 0 <= r['accepted'] <= r['draft_tokens'] or
                any(len(r[k]) != 64 or len(bytes.fromhex(r[k])) != 32
                    for k in ('payload_sha256', 'text_sha256'))):
            raise ValueError('bad completion')
        if mode != 'arrival' and r['offset_ns'] < end:
            raise ValueError('overlapping serial calls')
        if mode == 'arrival' and abs(r['source_offset_s']-r['offset_ns']/1e9) > 0.2:
            raise ValueError('late arrival')
        end = r['offset_ns'] + r['total_ns']
    return rows


def group(profile, label, n, mode, cache):
    return check(load(D/profile/(label+'.jsonl')), n, mode, cache)


def compare(before, after):
    keys = ['trace', 'index', 'payload_sha256', 'text_sha256', 'source_tokens', 'timing',
            'prompt_tokens', 'completion_tokens', 'cached_tokens', 'draft_tokens', 'accepted']
    if (not before or len(before) != len(after) or
            any(a[k] != b[k] for a,b in zip(before, after) for k in keys)):
        raise ValueError('mismatched outputs, request settings or cache state')
    a, b = span(before), span(after)
    return dict(original=a, candidate=b, reduction=100*(1-b/a))


def reports(profile='sp16'):
    for args in [('2048', 2048, 'serial', [0, 2048, 2112]), ('8192-first', 8192, 'first', [0])]:
        before, after = (group(p, *args) for p in ['b16tail', profile])
        yield args[0], compare(before, after), before, after


def integers(name):
    with (D/(name+'.csv')).open() as f:
        data = list(csv.DictReader(f))
    result = []
    for row in data:
        item = {k: (float(v) if k.endswith('_ms') or k=='max_error' else int(v))
                for k, v in row.items()}
        if (item['differing_fp32'] or item['max_error'] or item['threads']!=14 or
                any(not math.isfinite(v) or v <= 0 for k,v in item.items() if k.endswith('_ms'))):
            raise ValueError('timing or bitwise mismatch')
        result.append(item)
    return result


def attention(version):
    rows = integers('sparse-'+version)
    expected = [(64,128,128,0,3), (67,767,640,1,2), (65,513,311,2,1),
                (64,257,182,3,1), (64,385,64,4,1)]
    if version == 'guarded':
        expected.append((66,701,641,0,1))
    expected += [(128,1024,640,0,3), (128,4096,640,0,3), (64,16384,640,0,2), (64,66560,640,0,2)]
    if ([(r['queries'], r['keys'], r['visible'], r['pattern'], r['repeat']) for r in rows] !=
            [(q,k,v,p,i) for q,k,v,p,n in expected for i in range(n)]):
        raise ValueError('missing shape or repeat')
    return rows


def index(suffix):
    rows = integers('index-'+suffix)
    shapes = ([(512,16384,640,2)] if suffix == 'medium' else
              [(7,113,640,1), (64,1024,128,2), (512,4096,640,2), (64,66560,640,2)])
    if ([(r['queries'], r['keys'], r['stride'], r['repeat'], r['mode']) for r in rows] !=
            [(q,k,s,i,m) for q,k,s,n in shapes for i in range(n) for m in range(10)]):
        raise ValueError('missing indexer run')
    return rows


if __name__ == '__main__':
    for label, times, before, after in reports():
        print(label, times)
        for series in before, after:
            print([(r['prompt_tokens'],r['cached_tokens'],round(timing(r)['ttot'],4))
                   for r in series], 'reads GB', sum(r['read_bytes'] for r in series)*1e-9)
    for version in ('pilot', 'guarded'):
        rows = attention(version)
        print(version, 'checked floats', sum(r['queries']*64*512 for r in rows))
        for size in sorted(set(r['keys'] for r in rows)):
            print(size, *(round(median(r[k] for r in rows if r['keys']==size),4)
                          for k in ('tiled_ms','sparse_ms')))
    for version in ['2d','packed','medium']:
        rows = index(version)
        for size in sorted(set(r['keys'] for r in rows if r['repeat']==1)):
            print(version, size, 'second run reference / CPU / GPU ms',
                  [round(r['time_ms'],4) for r in rows if r['keys']==size and
                   r['repeat']==1 and r['mode'] in (0,1,6)])
