"""Audit the replay on the alternative CPU engine and the paired kernel integration test."""
import json
from agent_ttot import D, span, timing
from agent_kernels import group, compare
from decode_tuning import DATA, load


def engine(label):
    reference = json.loads((DATA/'tensor/agentx-engram.json').read_text())['candidate']['samples']
    rows = load(D/'engines'/(label+'.jsonl'))
    if [r['index'] for r in rows] != [0, 1, 2]:
        raise ValueError('wrong request order')
    for row, ref in zip(rows, reference):
        timing(row)
        if (row['payload_sha256'] != ref['payload_sha256'] or
                row['completion_tokens'] != ref['usage_completion_tokens'] or
                row['events'] != ref['usage_completion_tokens']):
            raise ValueError('changed request or completion length')
        same = (row['text_sha256'] == ref['text_sha256'] and
                row['prompt_tokens'] == ref['usage_prompt_tokens'])
        if same != row['matched']:
            raise ValueError('match flag disagrees with recorded output')
    if not 45e6 < rows[2]['offset_ns'] < 65e6 or rows[1]['offset_ns'] or rows[1]['read_bytes'] is not None:
        raise ValueError('invalid timing window')
    return dict(usage=[r['prompt_tokens'] for r in rows],
                cached=[r['cached_tokens'] for r in rows], matched=[r['matched'] for r in rows],
                warm_s=timing(rows[0])['ttot'], pair_s=span(rows[1:]), reads_gb=rows[2]['read_bytes']/1e9)


def integration():
    before, after = [group(p, '2048', 2048, 'serial', [0, 2048, 2112])
                     for p in ['sp16','ag3test']]
    return compare(before, after)


if __name__ == '__main__':
    for label in ['ik-default', 'ik-jinja']:
        print(label, engine(label))
    print('pilot vs integrated', integration())
