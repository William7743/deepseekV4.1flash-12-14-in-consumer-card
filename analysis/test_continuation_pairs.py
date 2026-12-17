"""Small synthetic tests for continuation receipt statistics."""

import json
import tempfile
import unittest
from pathlib import Path

from continuation_pairs import read_jsonl, summarize, summarize_pairs


def receipt(trial=0, index=1, mode="0", **changes):
    row = dict(
        trial=trial, index=index, mode=mode, payload_sha256="a" * 64,
        text_sha256="b" * 64, prompt_tokens=100, cached_tokens=80,
        completion_tokens=3, events=3, content_ns=[10_000_000, 20_000_000, 40_000_000],
        done_ns=50_000_000, total_ns=60_000_000, read_bytes=0,
        draft_tokens=4, accepted=2, restore_ms=1.0,
    )
    row.update(changes)
    return row


class ContinuationPairsTest(unittest.TestCase):
    def test_metrics_and_index_references(self):
        rows = [receipt(), receipt(1, mode="7", read_bytes=1_000_000_000),
                receipt(2, index=2, text_sha256="c" * 64),
                receipt(3, index=2, mode="7", text_sha256="c" * 64)]
        result = summarize(rows)
        groups = {(g["index"], g["mode"]): g for g in result["groups"]}
        stats = groups[1, "7"]
        self.assertEqual(stats["matched"]["median_itl_ms"], 15)
        self.assertAlmostEqual(stats["matched"]["median_decode_tokens_s"], 1000 / 15)
        self.assertEqual(stats["matched"]["p95_gap_ms"], 20)
        self.assertEqual(stats["all"]["read_gb"], 1)
        self.assertEqual(stats["matched_zero_read"]["requests"], 0)
        self.assertEqual(groups[2, "7"]["matched"]["requests"], 1)

    def test_mismatches_are_reported(self):
        result = summarize([receipt(mode="base"), receipt(1, mode="7", text_sha256="c" * 64,
                            cached_tokens=70, accepted=1, draft_tokens=3)], control="base")
        diag = next(r for r in result["receipts"] if r["mode"] == "7")
        self.assertEqual(set(diag["differences"]),
                         {"text_sha256", "cached_tokens", "accepted", "draft_tokens"})
        self.assertFalse(diag["matched"])
        candidate = next(g for g in result["groups"] if g["mode"] == "7")
        self.assertEqual(candidate["all"]["requests"], 1)
        self.assertEqual(candidate["matched"]["requests"], 0)

    def test_invalid_receipts(self):
        cases = [dict(events=2), dict(content_ns=[1, 3, 2]), dict(total_ns=1),
                 dict(restore_ms=float("nan")), dict(extra=[float("inf")]),
                 dict(accepted=5), dict(cached_tokens=101), dict(text_sha256=None),
                 dict(completion_tokens=4)]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize([receipt(**changes)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([receipt(), receipt(mode="7")])
        with self.assertRaisesRegex(ValueError, "missing control"):
            summarize([receipt(mode="7")])
        missing = receipt()
        del missing["prompt_tokens"]
        with self.assertRaises(ValueError):
            summarize([missing])

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            path.write_text(json.dumps(receipt()) + "\n", encoding="utf-8")
            self.assertEqual(len(list(read_jsonl(path))), 1)
            path.write_text("{bad}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                list(read_jsonl(path))

    def test_adjacent_pairs(self):
        rows = []
        for trial, mode in ((10, "0"), (11, "7"), (12, "7"), (13, "0")):
            for index in (1, 2):
                rows.append(receipt(trial, index, mode))
        rows[2]["content_ns"] = [10_000_000, 15_000_000, 30_000_000]
        rows[4]["read_bytes"] = 1
        rows[5]["text_sha256"] = "c" * 64
        result = summarize_pairs(reversed(rows))
        groups = {g["index"]: g for g in result["groups"]}
        self.assertEqual(groups[1]["retained_pairs"], 1)
        self.assertEqual(groups[1]["exclusion_reasons"], {"read_bytes": 1})
        self.assertEqual(groups[2]["exclusion_reasons"], {"mismatch_text_sha256": 1})
        self.assertEqual(groups[1]["candidate"]["median_itl_ms"], 10)
        self.assertEqual(groups[1]["median_paired_delta"]["median_itl_ms"], -5)
        self.assertEqual(groups[1]["candidate"]["p95_gap_ms"], 15)
        self.assertEqual(len(result["pairs"]), 4)

    def test_invalid_pair_structure(self):
        cases = [
            [receipt(0), receipt(2, mode="7")],
            [receipt(0), receipt(1, mode="7"), receipt(2)],
            [receipt(0), receipt(1, mode="7"), receipt(1, index=2, mode="7")],
            [receipt(0), receipt(0, index=2, mode="7"), receipt(1, mode="7"),
             receipt(1, index=2, mode="7")],
            [receipt(0), receipt(1, mode="7"), receipt(1, mode="7")],
            [receipt(0), receipt(1)],
            [receipt(0), receipt(1, mode="7"), receipt(2, mode="7"), receipt(3, mode="8")],
        ]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize_pairs(rows)

    def test_pooled_gaps_and_overlapping_exclusions(self):
        rows = [receipt(0), receipt(1, mode="7"), receipt(2), receipt(3, mode="7"),
                receipt(4), receipt(5, mode="7", read_bytes=5, accepted=1)]
        rows[3]["content_ns"] = [10_000_000, 11_000_000, 12_000_000]
        result = summarize_pairs(rows)["groups"][0]
        self.assertEqual(result["retained_pairs"], 2)
        self.assertEqual(result["excluded_pairs"], 1)
        self.assertEqual(result["exclusion_reasons"], {"read_bytes": 1, "mismatch_accepted": 1})
        self.assertEqual(result["candidate"]["p95_gap_ms"], 20)
        self.assertEqual(result["median_paired_delta"]["median_itl_ms"], -7)


if __name__ == "__main__":
    unittest.main()
