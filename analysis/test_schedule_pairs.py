"""Tests for paired sanitized schedule comparisons."""

import unittest

from schedule_pairs import compare, load_phase, row_metrics


def receipt(workload="d01", trial=0, index=1, **changes):
    row = dict(workload=workload, trial=trial, index=index, mode="test",
               payload_sha256="a" * 64, text_sha256="b" * 64,
               prompt_tokens=8, cached_tokens=0, completion_tokens=3,
               events=3, content_ns=[100, 200, 300], done_ns=400, total_ns=500,
               read_bytes=30, prefill_bytes=10, decode_bytes=20,
               draft_tokens=4, accepted=2, restore_ms=0)
    row.update(changes)
    return row


class ScheduleTests(unittest.TestCase):
    def test_match_and_drafts(self):
        result = compare([receipt()], [receipt(draft_tokens=5, accepted=3)])
        self.assertTrue(result["comparable"])
        self.assertEqual(result["rows"][0]["draft_delta"], 1)
        self.assertEqual(result["groups"]["code"]["pairs"], 1)
        self.assertEqual(result["groups"]["code"]["candidate_wins"]["tokens_s"], 0)
        strict = compare([receipt()], [receipt(draft_tokens=5)], require_drafts=True)
        self.assertFalse(strict["comparable"])
        self.assertEqual(strict["groups"], {})

    def test_mismatch_and_missing(self):
        result = compare([receipt(), receipt("C", 1)],
                         [receipt(text_sha256="c" * 64)])
        self.assertFalse(result["comparable"])
        self.assertEqual(len(result["diagnostics"]), 2)
        self.assertEqual(result["diagnostics"][0]["differences"], ["text_sha256"])

    def test_long_and_cache_groups(self):
        rows = [receipt("d01"), receipt("C", 1)]
        partial = compare(rows, [rows[0], receipt("C", 1, text_sha256="c"*64)])
        self.assertFalse(partial["comparable"])
        self.assertEqual(partial["groups"], {})
        rows = [receipt("L"), receipt("L", index=2, cached_tokens=8)]
        result = compare(rows, rows)
        self.assertEqual(set(result["groups"]), {"L1_cached0", "L2_cached8"})
        with self.assertRaises(ValueError):
            load_phase(rows[:1])
        with self.assertRaises(ValueError):
            load_phase(rows[::-1])

    def test_metrics(self):
        result = row_metrics(receipt())
        self.assertAlmostEqual(result["tokens_s"], 10000000)
        self.assertEqual(result["prefill_bytes"], 10)
        self.assertEqual(result["decode_bytes"], 20)

    def test_invalid(self):
        for row in (receipt(workload="secret"), receipt(content_ns=[1, 1, 2]),
                    receipt(read_bytes=1), receipt(index=2)):
            with self.assertRaises(ValueError):
                load_phase([row])
        with self.assertRaises(ValueError):
            load_phase([receipt(), receipt()])


if __name__ == "__main__":
    unittest.main()
