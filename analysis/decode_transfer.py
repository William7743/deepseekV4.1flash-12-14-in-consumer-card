"""Check the five new streamed questions without any saved response text."""
import hashlib
import math
import sys
from statistics import median
from pathlib import Path

from decode_tuning import DATA, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from draft_transfer import PROMPTS, ORDER, body

D = DATA / 'decode' / 'proposals'


def validate(rows, order=ORDER, reference=None, tasks=tuple(PROMPTS)):
    expected = [(name, i, w) for name in tasks for i, w in enumerate(order)]
    if [(r['task'], r['position'], r['limit']) for r in rows] != expected:
        raise ValueError('wrong task order or missing requests')
    refs = {} if reference is None else dict(reference)
    stats = {}
    for r in rows:
        name = r['task']
        signature = (r['output_sha256'], r['completion_tokens'], r['prompt_tokens'])
        refs.setdefault(name, signature)
        if signature != refs[name] or len(signature[0]) != 64:
            raise ValueError('answer changed')
        if (r['input_sha256'] != hashlib.sha256(body(name)).hexdigest() or
                r['text_events'] != r['completion_tokens'] or r['completion_tokens'] != 128 or
                r['cached_tokens'] != 0 or not 0 <= r['accepted'] <= r['draft_tokens']):
            raise ValueError('changed request, incomplete stream or draft counters')
        if (min(r['read_prefill_bytes'], r['read_decode_bytes']) < 0 or
                not all(math.isfinite(r[k]) and r[k] > 0 for k in ('ttft_ms', 'elapsed_ms'))):
            raise ValueError('invalid measurement')
        key = (name, r['limit'])
        path = (r['draft_tokens'], r['accepted'])
        if stats.setdefault(key, path) != path:
            raise ValueError('inconsistent verification count')
    return refs


def summary(rows):
    if not rows:
        raise ValueError('no requests')
    ms = [r['elapsed_ms']/(r['completion_tokens']-1) for r in rows]
    return dict(n=len(rows), tpot_ms=median(ms), tps=median(1000/x for x in ms),
                ttft_ms=median(r['ttft_ms'] for r in rows),
                read_bytes=sum(r['read_prefill_bytes']+r['read_decode_bytes'] for r in rows),
                decode_bytes=sum(r['read_decode_bytes'] for r in rows),
                accepted=rows[0]['accepted'], proposed=rows[0]['draft_tokens'])


def table():
    rows = load(D/'transfer.jsonl')
    validate(rows)
    for name in PROMPTS:
        group = [r for r in rows if r['task'] == name]
        yield name, 'first', summary(group[:1])
        for cap in (2, 3, 4):
            yield name, cap, summary([r for r in group[3:] if r['limit'] == cap])


if __name__ == '__main__':
    for name, cap, stats in table():
        print(name, cap, ' '.join(f'{k}={v:.3f}' for k, v in stats.items()))
