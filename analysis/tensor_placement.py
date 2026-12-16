"""Offline cache-admission study for one observed 55 to 128 token completion.

Only earlier and current routes are visible during the online simulation.
No model is run here. The result is a placement diagnostic, not a speed estimate.
"""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "measurements" / "tensor"
SLOTS = 3450
BYTES = 3 * 3870720
DIGEST = "40f579bd71e0239c8ddeb9ef827435df807fa6c013bdc975809d853a82ca7189"


def read_frames():
    with gzip.open(DATA / "interval-routes.json.gz", "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("The recorded route sequence changed")
    frames = json.loads(raw)
    if len(frames) != 54:
        raise ValueError("Expected 3 prefill and 51 verification passes")
    for group in frames:
        if len(group) != 40 or len({len(a) for a in group}) != 1:
            raise ValueError("Each step needs one selection list for all 40 layers")
        for layer in group:
            if len(layer) % 6 or any(
                type(e) is not int or not 0 <= e < 384 for e in layer
            ):
                raise ValueError("Invalid route choice")
            for i in range(0, len(layer), 6):
                if len(set(layer[i : i + 6])) != 6:
                    raise ValueError("Duplicate expert inside one top-six choice")
    if [len(g[0]) // 6 for g in frames[:3]] != [1, 50, 4] or sum(
        len(g[0]) // 6 for g in frames[3:]
    ) != 152:
        raise ValueError("Unexpected prompt or verification sizes")
    return frames


def counts(frames):
    return Counter(
        (layer, e) for g in frames for layer, ids in enumerate(g) for e in ids
    )


def describe(frames):
    prompt = counts(frames[:3])
    decode = counts(frames[3:])
    union = set(prompt) | set(decode)
    group_count = Counter(
        n for group in frames[3:] for ids in group for n in Counter(ids).values()
    )
    return dict(
        prefill=len(prompt),
        decode=len(decode),
        shared=len(set(prompt) & set(decode)),
        distinct=len(union),
        projected_GiB=len(union) * BYTES / (1 << 30),
        assignments=sum(decode.values()),
        groups=dict(group_count),
        positions_with_reuse=1 - group_count[1] / sum(decode.values()),
        hindsight_static_ceiling=sum(c for _, c in decode.most_common(SLOTS))
        / sum(decode.values()),
    )


def placement(frames, seed=0, threshold=2, count_positions=False, repeats=3):
    # Count ready device copies before applying a per-projection split.
    slots = set()
    visits = Counter()
    seeded = set()
    results = []
    for rep in range(repeats):
        ready, positions, admissions, groups, ready_groups = 0, 0, 0, 0, 0
        misses = set()
        for step, frame in enumerate(frames):
            for layer, active in enumerate(frame):
                freq = Counter((layer, e) for e in active)
                if step >= 3:
                    ready += sum(n for k, n in freq.items() if k in slots)
                    positions += len(active)
                    groups += len(freq)
                    ready_groups += sum(1 for k in freq if k in slots)
                    misses.update(set(freq) - slots)
                if len(active) > 36:
                    if seed and layer not in seeded:
                        seeded.add(layer)
                        for k in sorted(freq, key=lambda k: (-freq[k], k[1]))[:seed]:
                            if len(slots) < SLOTS and freq[k] >= threshold:
                                slots.add(k)
                    continue
                for k, n in freq.items():
                    if k not in slots and len(slots) < SLOTS:
                        visits[k] += n if count_positions else 1
                        if visits[k] >= 2:
                            slots.add(k)
                            admissions += int(step >= 3)
        results.append(
            dict(
                iteration=rep + 1,
                eligible=ready / positions,
                eligible_groups=ready_groups / groups,
                decode_admissions=admissions,
                distinct_missing=len(misses),
                slots=len(slots),
            )
        )
    return results


def main():
    frames = read_frames()
    print(json.dumps(describe(frames), indent=2))
    print(
        "Seed, minimum frequency, position count, eligible assignments in three decodes, first missing groups, first admissions"
    )
    for width in (0, 8, 16, 24, 32, 48, 64):
        for minimum in [2] if not width else [2, 3, 4]:
            for by_position in [False, True]:
                runs = placement(frames, width, minimum, by_position)
                print(
                    width,
                    minimum,
                    int(by_position),
                    *(f"{r['eligible']:.2%}" for r in runs),
                    runs[0]["distinct_missing"],
                    runs[0]["decode_admissions"],
                )


if __name__ == "__main__":
    main()
