"""Regression checks for the public, redacted continuation fixtures."""
from copy import deepcopy
import unittest

from continuation_report import DATA, check_aiperf, check_live, check_long, check_widths, report
from continuation_pairs import read_jsonl


class ReportTest(unittest.TestCase):
    def test_long_release(self):
        rows = list(read_jsonl(DATA / "release/release.jsonl"))
        pairs = check_long(rows)
        self.assertEqual([r["retained_pairs"] for r in pairs], [4, 4])
        for r in pairs:
            self.assertTrue(all(t < 0 for t in r["itl_changes_ms"]))
        self.assertAlmostEqual(pairs[0]["candidate"]["median_itl_ms"], 85.586, places=2)
        self.assertAlmostEqual(pairs[1]["candidate"]["median_itl_ms"], 84.950, places=2)

    def test_reject_different_work_or_storage(self):
        rows = list(read_jsonl(DATA / "release/release.jsonl"))
        for change in (dict(text_sha256="0" * 64), dict(cached_tokens=132223),
                       dict(read_bytes=4096), dict(draft_tokens=1000)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = deepcopy(rows)
                bad[2].update(change)
                check_long(bad)

    def test_native_profile(self):
        data = list(read_jsonl(DATA / "agentx/wide.jsonl"))
        summary = check_aiperf(data)
        self.assertEqual(summary["retained_pairs"], 4)
        self.assertAlmostEqual(summary["all"]["127"]["inter_token_latency"], 61.900, places=2)
        data[0]["read_bytes"] = 1
        self.assertEqual(check_aiperf(data)["retained_pairs"], 3)
        data[3]["samples"][1]["payload_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            check_aiperf(data)

    def test_full_report(self):
        result = report()
        self.assertEqual(result["historical_checks"]["guarded_xy"], {"matched": 8, "total": 8})
        self.assertEqual(result["historical_checks"]["diagnostic_coding"]["matched"], 0)
        self.assertEqual(result["native_guarded"]["retained_pairs"], 3)
        self.assertAlmostEqual(result["operator_ms"]["unrolled/127/3/(subtotal)"], 142.68, places=2)

    def test_live_keeps_cold_and_warm_records(self):
        rows = list(read_jsonl(DATA / "live/confirm.jsonl"))
        ref = list(read_jsonl(DATA / "guarded/long.jsonl"))
        groups = check_live(rows, ref)
        self.assertEqual(groups["1"]["all"]["requests"], 5)
        self.assertEqual(groups["2"]["warm"]["requests"], 3)
        self.assertAlmostEqual(groups["1"]["warm"]["median_decode_tokens_s"], 13.041, places=3)
        rows[4]["read_bytes"] = 1024
        with self.assertRaises(ValueError):
            check_live(rows, ref)

    def test_widths_only_vary_draft_counts(self):
        rows = list(read_jsonl(DATA / "widths/long.jsonl"))
        order = [2, 3, 4, 5, 5, 4, 3, 2]
        group = check_widths(rows, order, (1, 2))
        self.assertEqual(group["1"]["5"]["requests"], 2)
        self.assertGreater(group["1"]["3"]["read_gb"], 0)
        rows[6]["text_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            check_widths(rows, order, (1, 2))


if __name__ == "__main__":
    unittest.main()
