"""Offline tests for paired KV measurement summaries."""

import math
import unittest

from kv_pairs import summarize


def record(mode_name, pair=1, **changes):
    row = {
        "level": 10,
        "pair": pair,
        "mode": mode_name,
        "prompt_tokens": 100,
        "cached_tokens": 20,
        "completion_tokens": 3,
        "input_sha256": "a" * 64,
        "output_sha256": "b" * 64,
        "timestamps_relative_s": [1.0, 1.1, 1.3],
        "read_decode_bytes": 0,
        "draft_tokens": 2,
        "accepted": 1,
    }
    row.update(changes)
    return row


class PairTests(unittest.TestCase):
    def test_order_and_disk_subsets(self):
        rows = [
            record("dynamic", 2, read_decode_bytes=10**9),
            record("host"),
            record("host", 2),
            record("dynamic"),
        ]
        result = summarize(rows)
        self.assertEqual(result, summarize(reversed(rows)))
        self.assertEqual([p["zero_read"] for p in result["pairs"]], [True, False])
        dynamic = next(g for g in result["levels"] if g["mode"] == "dynamic")
        self.assertEqual(dynamic["matched"]["requests"], 2)
        self.assertEqual(dynamic["matched"]["read_decode_gb"], 1)
        metrics = dynamic["matched_zero_read"]
        self.assertEqual(metrics["requests"], 1)
        self.assertAlmostEqual(metrics["median_itl_ms"], 150)
        self.assertAlmostEqual(metrics["median_decode_tokens_s"], 1 / 0.15)
        self.assertAlmostEqual(metrics["p95_gap_ms"], 200)
        self.assertEqual(metrics["median_ttft_s"], 1)

    def test_differences_excluded_and_reported(self):
        result = summarize(
            [
                record("host"),
                record(
                    "dynamic",
                    output_sha256="c" * 64,
                    cached_tokens=10,
                    draft_tokens=3,
                    accepted=2,
                ),
            ]
        )
        pair = result["pairs"][0]
        self.assertFalse(pair["matched"])
        self.assertEqual(
            pair["differences"],
            ["output_sha256", "cached_tokens", "draft_tokens", "accepted"],
        )
        for group in result["levels"]:
            self.assertEqual(group["all"]["requests"], 1)
            self.assertEqual(group["matched"]["requests"], 0)

    def test_core_mismatches_and_levels(self):
        result = summarize(
            [
                record("host"),
                record(
                    "dynamic",
                    input_sha256="d" * 64,
                    prompt_tokens=101,
                    completion_tokens=4,
                    timestamps_relative_s=[1, 2, 3, 4],
                ),
                record("host", level=20),
                record("dynamic", level=20),
            ]
        )
        self.assertEqual(
            result["pairs"][0]["differences"],
            ["input_sha256", "prompt_tokens", "completion_tokens", "timestamp_count"],
        )
        self.assertEqual(len(result["levels"]), 4)

    def test_empty_and_single_fragment(self):
        self.assertEqual(summarize([]), {"pairs": [], "levels": []})
        rows = [
            record(mode, timestamps_relative_s=[1.0], completion_tokens=1)
            for mode in ("host", "dynamic")
        ]
        self.assertIsNone(summarize(rows)["levels"][0]["matched"]["median_itl_ms"])

    def test_bad_records(self):
        for changes in (
            {"pair": 0},
            {"completion_tokens": 4},
            {"level": True},
            {"mode": "other"},
            {"input_sha256": "A" * 64},
            {"cached_tokens": 101},
            {"accepted": 3},
            {"read_decode_bytes": -1},
            {"timestamps_relative_s": []},
            {"timestamps_relative_s": None},
            {"timestamps_relative_s": [1, math.inf]},
            {"timestamps_relative_s": [math.nan]},
            {"timestamps_relative_s": [1, 1]},
            {"timestamps_relative_s": [0]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize([record("host", **changes)])
        for rows in ([record("host")], [record("host"), record("host")], [None]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
