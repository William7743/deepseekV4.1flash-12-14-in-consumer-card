import csv
import unittest

import budget


class StepsTest(unittest.TestCase):
    def test_archived_step_totals(self):
        path = budget.ROOT / "measurements"
        rows = list(budget.decode_steps(path / "verify-trace.txt", 13))
        with (path / "verification.csv").open(encoding="utf8") as f:
            self.assertEqual(
                [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)], rows
            )
        self.assertEqual(sum(r["target_us"] for r in rows), 2163009)
        self.assertEqual(sum(r["draft_us"] for r in rows), 225040)
        self.assertEqual(sum(r["aux_us"] for r in rows), 15836)
        ref = budget.read_groups()["staged-xy"][-1]
        self.assertEqual(len(rows) + ref["accepted"], 31)
        self.assertEqual(2 * len(rows), ref["draft_tokens"])
        self.assertEqual(ref["read_decode_bytes"], 0)
        self.assertAlmostEqual(sum(budget.intervals(ref)), 2449.37443, places=4)

    def test_refuses_longer_window(self):
        with self.assertRaises(ValueError):
            list(budget.decode_steps(budget.ROOT / "measurements/verify-trace.txt", 14))
