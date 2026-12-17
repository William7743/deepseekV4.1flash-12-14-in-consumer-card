"""Tests for causal expert hint screening."""

import unittest
from unittest.mock import patch

from expert_predict import LAYERS, Predictor, evaluate, load_routes, validate


def raw_frame():
    return [list(range(6)) for _ in range(LAYERS)]


class ExpertPredictTests(unittest.TestCase):
    def test_duplicate_handling(self):
        frame = raw_frame()
        for row in frame:
            row.extend(range(6))
        self.assertEqual(validate([frame])[0][0], frozenset(range(6)))
        frame[0][1] = 0
        with self.assertRaises(ValueError):
            validate([frame])

    def test_invalid_shapes_and_values(self):
        bad = [[], [raw_frame()[:-1]]]
        for value in (-1, 384, True, 1.5, "1"):
            frame = raw_frame()
            frame[2][0] = value
            bad.append([frame])
        frame = raw_frame()
        frame[1].append(7)
        bad.append([frame])
        frame = raw_frame()
        frame[0] = [1]
        bad.append([frame])
        for frames in bad:
            with self.subTest(frames=str(frames)[:60]), self.assertRaises(ValueError):
                validate(frames)

    def test_target_change_does_not_change_first_prediction(self):
        train = validate([raw_frame()])
        original = validate([raw_frame()])[0]
        changed = list(original)
        changed[1] = frozenset(range(100, 106))

        def first_prediction(frame):
            calls = []
            original_predict = Predictor.predict

            def record(model, layer, source, method, k):
                result = original_predict(model, layer, source, method, k)
                if len(calls) < 3:
                    calls.append((layer, method, result))
                return result

            with patch.object(Predictor, "predict", record):
                evaluate({"held": [frame], "train": train})
            return calls

        self.assertEqual(first_prediction(original), first_prediction(changed))

    def test_recent_filter_has_no_current_step_leakage(self):
        common = validate([raw_frame()])[0]
        changed = list(common)
        changed[3] = frozenset(range(6, 12))
        report = evaluate(
            {"test": [common, changed], "train": [common, common]}, recent=1
        )
        r = report["test"]
        self.assertEqual(r["scored_forwards"], 1)
        for row in r["results"]:
            self.assertEqual(row["actual"], 6)
            self.assertEqual(row["distinct_used"], 6)
            self.assertEqual(row["issued"], 39 * row["k"])
            self.assertEqual(row["useful"], min(6, row["k"]))
            self.assertEqual(row["by_layer"][2]["layer"], 3)
            self.assertEqual(row["by_layer"][2]["useful"], min(6, row["k"]))
            self.assertEqual(
                row["unused_bytes_upper"], (row["issued"] - row["useful"]) * 3 * 3870720
            )
        with self.assertRaises(ValueError):
            evaluate({"test": [common]}, recent=1)

    def test_real_decode_counts(self):
        data = load_routes()
        expected = {
            "X": (15, 7491, 2588),
            "Y": (13, 6699, 2384),
            "interval": (51, 26252, 5534),
        }
        for name, frames in data.items():
            actual = sum(len(row) for frame in frames for row in frame[1:])
            distinct = len(
                {
                    (layer, e)
                    for frame in frames
                    for layer, row in enumerate(frame)
                    if layer
                    for e in row
                }
            )
            self.assertEqual((len(frames), actual, distinct), expected[name])


if __name__ == "__main__":
    unittest.main()
