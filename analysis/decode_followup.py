"""Untraced client windows for the two changes investigated with muPTI."""
import csv
from statistics import median

from decode_tuning import DATA, load, summarize, verify

D = DATA / "decode" / "followup"
ORDER = (0, 119, 375, 503, 503, 375, 119, 0, 375, 503, 0, 119, 119, 0, 503, 375)


def refs():
    return {x["task"]: x for f in ("live-repeat.jsonl", "eg-long.jsonl")
            for x in load(DATA / "tensor" / f)}


def client():
    rows = load(D / "client.jsonl")
    ref = refs()
    modes = (511, 503, 375, 119, 0, 503, 375, 503, 503) + ORDER + (511, 503, 0, 503) + ORDER
    seq = []
    for i, m in enumerate(modes, 1):
        phase = "warmup" if i <= 6 or 26 <= i <= 29 else "test"
        if i in [7, 8, 9]:
            phase = "trace" if i <= 8 else "drain"
        for task in (["X", "Y"] if i <= 25 else ["intervals"]):
            seq.append((i, m, phase, task))
    if [(r["round"], r["mode"], r["phase"], r["task"]) for r in rows] != seq:
        raise ValueError("unexpected request sequence")
    verify(rows, ref)
    for row in rows:
        if any(row[k] != ref[row["task"]][k] for k in ("accepted", "draft_tokens")):
            raise ValueError("changed speculative path")
    return rows


def groups(rows):
    for probe in ("short", "coding"):
        for mode in (0, 119, 375, 503):
            yield probe, mode, [r for r in rows if r['phase'] == 'test' and r['mode'] == mode
                                and (r['task'] in ('X', 'Y')) == (probe == 'short')]


def sweep(path, rounds):
    ref = refs()
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [(int(r['round']), r['task']) for r in rows] != [(i, t) for i in range(1, rounds+1) for t in 'XY']:
        raise ValueError("wrong sweep order")
    pairs = []
    for x, y in zip(rows[::2], rows[1::2]):
        for r in (x, y):
            if not all(r[k] == str(ref[r['task']][k]) for k in ('accepted', 'draft_tokens', 'output_sha256')):
                raise ValueError("changed reply")
            if not (float(r['decode_ms']) > 0 and float(r['ttft_ms']) > 0 and int(r['read_bytes']) >= 0):
                raise ValueError("invalid measurements")
        keys = ('mode', 'query_pct', 'expert_pct')
        if any(x[k] != y[k] for k in keys):
            raise ValueError("settings changed between X and Y")
        pairs.append((tuple(int(x[k]) for k in keys), (float(x['decode_ms'])+float(y['decode_ms'])) / 62))
    return pairs


def show_pairs(pairs):
    for key in sorted({k for k, _ in pairs}):
        values = [v for k, v in pairs if k == key]
        print(key, 'pairs', len(values), 'median pair mean TPOT', round(median(values), 3))


if __name__ == '__main__':
    for name, mode, rows in groups(client()):
        print(name, mode, ' '.join(f'{k}={v:.6f}' for k, v in summarize(rows).items()))
    placement = sweep(D / 'placement.csv', 36)
    print('Query assignment sweep')
    show_pairs(placement[6:16])
    print('Expert assignment sweep')
    show_pairs(placement[16:30])
