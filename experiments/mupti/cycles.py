"""Export complete DSpark verification cycles after a single coding prefill."""
import argparse
import csv
from pathlib import Path
from read_trace import read_cpu


def export(frames):
    header = [(r.nodes, r.t) for r in frames[:6]]
    if header != [(4920, 1), (25, 0), (5004, 50), (25, 0), (4993, 4), (25, 0)]:
        raise ValueError("unexpected prefill layout for the 55-token probe")
    if len(frames) < 9 or (len(frames) - 6) % 3:
        raise ValueError("incomplete cycle")
    for i in range(6, len(frames), 3):
        draft, target, update = frames[i:i+3]
        # DSpark reserves a different graph for cap 5, even in width-2 mode.
        if ((draft.nodes, draft.t) not in {(382, 2), (397, 2), (409, 3), (421, 4)}
                or (target.nodes, update.nodes) != (4993, 25)):
            raise ValueError("expected draft, target, feature update")
        if not (draft.end <= target.start and target.end <= update.start):
            raise ValueError('overlapping graphs')
        times = dict(experts=0, query=0, output_ab=0, attention=0, rest=target.end-target.start)
        prior = target.start
        for a, b, name in target.ranges:
            if not prior <= a <= b <= target.end:
                raise ValueError('invalid host interval')
            prior = b
            group = None
            if name in ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight'):
                group = 'experts'
            elif name in ('attn_q_a.weight', 'attn_q_b.weight'):
                group = 'query'
            elif name in ('attn_output_a.weight', 'attn_output_b.weight'):
                group = 'output_ab'
            elif name == 'FLASH_ATTN_EXT':
                group = 'attention'
            if group is not None:
                times[group] += b-a
                times['rest'] -= b-a
        yield dict(graph=target.index, draft_positions=draft.t, target_positions=target.t,
                   draft_ns=draft.end-draft.start, target_ns=target.end-target.start,
                   features_ns=update.end-update.start,
                   **{k+'_ns': v for k, v in times.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = list(export(read_cpu(args.cpu)))
    with args.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator=chr(10))
        w.writeheader()
        w.writerows(data)
    print(len(data), 'complete cycles')
