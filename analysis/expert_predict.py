"""Causal, offline screening of next-layer expert hints on recorded forwards.

Each observation is a target forward, possibly containing several positions.
Hints are layer/expert pairs. Layer zero is never scored. Training uses the
other prompts' decode forwards in X, Y, interval order. Each held-out forward
is predicted and scored before updating the model. No prefill is used for
training or scoring.
"""

import argparse
from collections import Counter, defaultdict, deque
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYERS = 40
EXPERTS = 384
MATRIX_BYTES = 3_870_720
KS = (1, 2, 4, 8)
DECAY = 0.85


def validate(frames):
    """Validate forward shape and top-six selections, returning distinct sets."""
    if not isinstance(frames, list) or not frames:
        raise ValueError("Expected nonempty forwards")
    result = []
    for frame in frames:
        if not isinstance(frame, list) or len(frame) != LAYERS:
            raise ValueError("Expected 40 layers")
        if not isinstance(frame[0], list) or not frame[0] or len(frame[0]) % 6:
            raise ValueError("Expected groups of six IDs")
        width = len(frame[0])
        layers = []
        for row in frame:
            if not isinstance(row, list) or len(row) != width:
                raise ValueError("Inconsistent position count")
            if any(type(e) is not int or not 0 <= e < EXPERTS for e in row):
                raise ValueError("Invalid expert ID")
            if any(len(set(row[i : i + 6])) != 6 for i in range(0, width, 6)):
                raise ValueError("Duplicate expert in one position")
            layers.append(frozenset(row))
        result.append(layers)
    return result


def load_routes(root=ROOT):
    """Load decode-only forwards, checking the recorded prefill boundary."""
    data = {}
    for name, count in (("X", 15), ("Y", 13)):
        frames = json.loads(
            (root / "measurements" / "route" / (name + ".json")).read_text(
                encoding="utf8"
            )
        )
        if len(frames) != count or any(len(f[0]) not in (6, 18) for f in frames):
            raise ValueError("Unexpected X/Y decode recording")
        data[name] = validate(frames)
    with gzip.open(
        root / "measurements" / "tensor" / "interval-routes.json.gz",
        "rt",
        encoding="utf8",
    ) as f:
        frames = json.load(f)
    if len(frames) != 54 or [len(f[0]) // 6 for f in frames[:3]] != [1, 50, 4]:
        raise ValueError("Unexpected interval prefill")
    if sum(len(f[0]) // 6 for f in frames[3:]) != 152:
        raise ValueError("Unexpected interval verification positions")
    checked = validate(frames)
    data["interval"] = checked[3:]
    return data


class Predictor:
    """Per-layer decayed counts plus adjacent-layer conditional counts."""

    def __init__(self):
        self.hot = [Counter() for _ in range(LAYERS)]
        self.weight = 0.0
        self.pairs = [defaultdict(Counter) for _ in range(LAYERS)]
        self.exposures = [Counter() for _ in range(LAYERS)]
        self.previous = [frozenset() for _ in range(LAYERS)]

    def predict(self, layer, source, method, k):
        """Source contains only the current preceding layer's selected IDs."""
        hot = self.hot[layer]
        if method == "previous":
            return sorted(
                range(EXPERTS),
                key=lambda e: (e not in self.previous[layer], -hot[e], e),
            )[:k]
        if method not in ("hot", "conditional"):
            raise ValueError("Unknown method")
        # Normalize the marginal to a probability of selection per forward.
        scale = max(self.weight, 1.0)

        def score(e):
            marginal = hot[e] / scale
            if method == "hot" or not source:
                return marginal
            conditional = sum(
                (self.pairs[layer].get(s, {}).get(e, 0) + marginal)
                / (self.exposures[layer][s] + 1)
                for s in source
            ) / len(source)
            return 0.5 * marginal + 0.5 * conditional

        return sorted(range(EXPERTS), key=lambda e: (-score(e), -hot[e], e))[:k]

    def update(self, frame):
        """Commit the complete observed forward after its predictions."""
        for layer, active in enumerate(frame):
            hot = self.hot[layer]
            for e in list(hot):
                hot[e] *= DECAY
            hot.update(active)
            if layer:
                for source in frame[layer - 1]:
                    self.exposures[layer][source] += 1
                    self.pairs[layer][source].update(active)
        self.weight = DECAY * self.weight + 1
        self.previous = list(frame)


def evaluate(data, recent=0):
    """Leave one prompt out and score before updating.

    Recent selections are a proxy for reuse. They do not tell us which
    matrices are resident on the GPU or which pages the OS will read.
    """
    if type(recent) is not int or not 0 <= recent <= 4:
        raise ValueError("Use a history length between zero and four")
    if any(len(x) <= recent for x in data.values()):
        raise ValueError("Insufficient history to score this split")
    methods = ("hot", "conditional") if recent else ("hot", "conditional", "previous")
    reports = {}
    for held in data:
        model = Predictor()
        training = [name for name in data if name != held]
        for name in training:
            for frame in data[name]:
                model.update(frame)
        model.previous = [frozenset() for _ in range(LAYERS)]
        history = deque(maxlen=recent)
        stats = {
            (method, k, layer): dict(issued=0, useful=0, actual=0, distinct=set())
            for method in methods
            for k in KS
            for layer in range(1, LAYERS)
        }
        for frame in data[held]:
            if len(history) < recent:
                model.update(frame)
                history.append(frame)
                continue
            for layer in range(1, LAYERS):
                seen = set().union(*(prior[layer] for prior in history))
                actual = frame[layer] - seen
                for method in methods:
                    candidates = model.predict(
                        layer, frame[layer - 1], method, max(KS) + len(seen)
                    )
                    ranked = [e for e in candidates if e not in seen]
                    for k in KS:
                        hints = set(ranked[:k])
                        s = stats[method, k, layer]
                        s["issued"] += len(hints)
                        s["useful"] += len(hints & actual)
                        s["actual"] += len(actual)
                        s["distinct"].update(actual)
            model.update(frame)
            history.append(frame)

        def metrics(issued, useful, actual, distinct):
            return dict(
                issued=issued,
                useful=useful,
                actual=actual,
                distinct_used=distinct,
                precision=useful / issued if issued else 0,
                recall=useful / actual if actual else 0,
                unused_bytes_upper=(issued - useful) * 3 * MATRIX_BYTES,
            )

        rows = []
        for method in methods:
            for k in KS:
                by_layer = []
                for layer in range(1, LAYERS):
                    s = stats[method, k, layer]
                    by_layer.append(
                        dict(
                            layer=layer,
                            **metrics(
                                s["issued"],
                                s["useful"],
                                s["actual"],
                                len(s["distinct"]),
                            ),
                        )
                    )
                totals = [
                    sum(r[key] for r in by_layer)
                    for key in ("issued", "useful", "actual", "distinct_used")
                ]
                rows.append(
                    dict(method=method, k=k, **metrics(*totals), by_layer=by_layer)
                )
        reports[held] = dict(
            training_forwards={n: len(data[n]) for n in training},
            excluded_recent=recent,
            scored_forwards=len(data[held]) - recent,
            scored_layers=LAYERS - 1,
            results=rows,
        )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Print full machine-readable report"
    )
    parser.add_argument(
        "--recent",
        type=int,
        choices=range(5),
        default=0,
        help="Exclude IDs seen in the previous N complete forwards",
    )
    args = parser.parse_args()
    result = evaluate(load_routes(), args.recent)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, report in result.items():
            print(
                name,
                "training",
                report["training_forwards"],
                "scored",
                report["scored_forwards"],
            )
            for r in report["results"]:
                print(
                    "{method:11} k={k} issued={issued} useful={useful} actual={actual} "
                    "distinct={distinct_used} precision={precision:.3f} recall={recall:.3f} "
                    "unused_bytes_upper={unused_bytes_upper}".format(**r)
                )


if __name__ == "__main__":
    main()
