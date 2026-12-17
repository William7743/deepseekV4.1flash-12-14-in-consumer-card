"""Keep slow receipts, reference matching and all setup phases in the report."""
from pathlib import Path
import tempfile
import unittest

from adaptive_report import BASE, all_runs, both_orders, check_faults, read_run


class AdaptiveReportTest(unittest.TestCase):
    def test_opposite_starts_pool_only_the_scored_phases(self):
        data = all_runs()
        pool = both_orders(data, ("mapped-code", "mapped-long"))
        self.assertEqual([x["requests"] for x in pool], [12, 12, 12])
        self.assertEqual(pool[0]["count_at_least_21"], 12)
        self.assertAlmostEqual(pool[0]["median_decode_tokens_s"], 22.342, places=3)
        self.assertLess(pool[1]["min_decode_tokens_s"], 12)
        with self.assertRaises(ValueError):
            both_orders(data, ("mapped-code", "retire"))
        with self.assertRaises(ValueError):
            both_orders(data, ("mapped-code", "long-start"))

    def test_complete_report_and_first_unseen_task(self):
        data = all_runs()
        report = {p["name"]: p for p in data["mapped-code"]}
        self.assertEqual(report["cross"]["responses"], 18)
        cold = next(x for x in report["lru"]["requests"]
                    if x["workload"] == "P" and x["kind"] == "switch")
        self.assertEqual(cold["requests"], 4)
        self.assertEqual(cold["count_at_least_21"], 3)
        self.assertLess(cold["decode_tokens_s"][0], 11.0)
        self.assertGreater(cold["median_decode_tokens_s"], 28.0)

    def test_reject_skipped_and_reordered_trials(self):
        folder = BASE / "original"
        for phases in ([], [("swap", "LCLCLC")],
                       [("warm", "LLL"), ("work", "CCCC"), ("swap", "CLCLCL")],
                       [("work", "CCCC"), ("warm", "LLL"), ("swap", "LCLCLC")]):
            with self.assertRaises(ValueError):
                read_run(folder, {"phases": phases})

    def test_faults_must_cover_the_same_request(self):
        path = BASE / "mapped-code" / "cross.faults.csv"
        with tempfile.TemporaryDirectory() as d:
            sample = Path(d) / "sample.csv"
            sample.write_text("\n".join(path.read_text().splitlines()[:2]))
            with self.assertRaises(ValueError):
                check_faults(sample, [])
            with self.assertRaises(ValueError):
                check_faults(sample, [dict(trial=0, workload="L", index=1)])


if __name__ == "__main__":
    unittest.main()
