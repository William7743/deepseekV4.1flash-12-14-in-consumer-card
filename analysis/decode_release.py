"""Check the installed decode profile without needing access to the server."""
import json
from pathlib import Path
import re
import hashlib
from decode_followup import refs
from decode_tuning import DATA, load, summarize, verify
from decode_prefix import checked, report

FIRST = DATA / 'decode' / 'cert1'
SOURCE = Path(__file__).resolve().parents[1] / 'experiments' / 'decode'


def release(folder=FIRST):
    reference = refs()
    cases = json.loads((DATA / 'release-checks.json').read_text(encoding='utf-8'))['held_out']
    hold = load(folder / 'heldout.jsonl')
    if len(hold) != 3:
        raise ValueError('incomplete held-out test')
    for orig, r in zip(cases, hold):
        if (not r['matched'] or r['output_sha256'] != orig['hybrid_sha256'] or r['cached_tokens'] or
                any(r[k] != orig[k] for k in ('task', 'prompt_tokens', 'completion_tokens'))):
            raise ValueError('changed held-out result')
    streams = {}
    for kind, n in zip(('short', 'code', 'repeat'), (10, 6, 12)):
        rows = load(folder / (kind + '.jsonl'))
        if len(rows) != n:
            raise ValueError('wrong window length')
        verify(rows, reference)
        for r in rows:
            if (kind == 'code') != (r['task'] == 'intervals'):
                raise ValueError('wrong workload')
            if any(r[k] != reference[r['task']][k] for k in ('draft_tokens', 'accepted')):
                raise ValueError('changed speculative counters')
        streams[kind] = rows
    kv = checked(folder / 'kv.jsonl', (-1,) * 4)
    return streams, kv, hold


def kernels(folder=FIRST):
    outputs = 0
    for name, widths in [('check', [2304, 5120]), ('gpu-check-0', [5120]), ('gpu-check-1', [5120])]:
        text = (folder / (name + '.txt')).read_text()
        vals = [(int(t), int(m), int(n)) for t, m, n in
                re.findall(r'T(\d+) .*?mismatch[ =](\d+)/(\d+)', text)]
        if vals != [(t, 0, rows*t) for rows in widths for t in range(1, 7)]:
            raise ValueError('missing kernel results or a mismatch')
        outputs += sum(n for t, m, n in vals)
    return outputs


def show(folder=FIRST):
    streams, kv, hold = release(folder)
    print(folder.name, 'requests', sum(map(len, streams.values())) + len(kv) + len(hold))
    for name, rows in streams.items():
        for which, window in [('first', rows[:1]), ('all', rows), ('last four', rows[-4:])]:
            print(name, which, ' '.join(f'{k}={v:.4f}' for k, v in summarize(window).items()))
    print('Restored prefixes, last three per length')
    report(kv, 1)


if __name__ == '__main__':
    print('Synthetic outputs checked', kernels())
    for patch in ('decode.patch', 'graphs.patch'):
        print(patch, hashlib.sha256((SOURCE / patch).read_bytes()).hexdigest())
    show()
