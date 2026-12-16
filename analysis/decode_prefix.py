"""Validate restored-prefix trials and print matched one-slot results."""
import math

from decode_tuning import DATA, load, summarize

LEVELS = (128, 512, 2048, 4096, 8192)
FIRST = DATA / 'decode' / 'matched' / 'prefix.jsonl'


def checked(path=FIRST, order=(8, 7, 0, 7, 7, 0, 7, 0, 0, 7), levels=LEVELS):
    rows = load(path)
    refs = {r['level']: r for r in load(DATA / 'kv' / 'confirm.jsonl') if r['mode'] == 'host'}
    expected = [(level, index, mode) for level in levels for index, mode in enumerate(order, 1)]
    if [(r['level'], r['idx'], r['mode']) for r in rows] != expected:
        raise ValueError("wrong prefix trial order")
    for r in rows:
        ref = refs[r['level']]
        keys = ('input_sha256', 'output_sha256', 'prompt_tokens', 'completion_tokens',
                'cached_tokens', 'accepted', 'draft_tokens')
        if any(r[k] != ref[k] for k in keys) or r['cached_tokens'] != r['level'] - 8:
            raise ValueError("changed request, prefix, draft counters or answer")
        t = r['timestamps_relative_s']
        if len(t) != 32 or not all(math.isfinite(v) and v > 0 for v in t) or sorted(t) != t or t[-1] <= t[0]:
            raise ValueError("invalid response events")
        if min(r['read_prompt_bytes'], r['read_decode_bytes']) < 0:
            raise ValueError("invalid read counters")
        r['read_prefill_bytes'] = r.pop('read_prompt_bytes')
    return rows


def report(rows, drop=2):
    for level in sorted({r["level"] for r in rows}):
        trial = [r for r in rows if r['level'] == level and r['idx'] > drop]
        for mode in sorted({r['mode'] for r in trial}):
            arm = [r for r in trial if r['mode'] == mode]
            stats = summarize(arm)
            print(level, mode, ' '.join(f'{k}={v:.3f}' for k, v in stats.items()),
                  'accepted', arm[0]['accepted'], '/', arm[0]['draft_tokens'])


if __name__ == '__main__':
    report(checked())
    order = (127, 7, 23, 119, 7, 23, 55, 119, 119, 55, 23, 7, 55, 119, 7, 23, 23, 7, 119, 55)
    print("Second process, one 8192-token case")
    report(checked(FIRST.parent / 'kernels.jsonl', order, (8192,)), 4)
    print("Reverse order, modes 0 and 119")
    report(checked(FIRST.parent / 'prefix-retest.jsonl', (127, 119, 0, 119, 119, 0, 119, 0, 0, 119),
                   tuple(reversed(LEVELS))))
