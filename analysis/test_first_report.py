"""Archive integrity and measurement conventions for the first-use probes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import first_report as rep


class ReportTests(unittest.TestCase):
    def test_calibration_and_controls(self):
        rep.verify_source()
        for variant in ("ram-reference", "light"):
            primer, stage = rep.load_period(rep.DATA / variant, rep.DEV)
            self.assertEqual(len(primer), 6)
            self.assertEqual(len(stage), 9)
            self.assertEqual(stage[0]["cached_tokens"], 0)

    def test_mismatched_request_cannot_pass_as_a_new_case(self):
        a = list(rep.read_jsonl(rep.DATA / "light" / "exposure.jsonl"))[0]
        a["payload_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            rep.validate_payload(a)

    def test_primer_rejects_a_hidden_warmup(self):
        d = rep.DATA / "light"
        with TemporaryDirectory() as dst:
            other = Path(dst)
            primer = (d / "learn.jsonl").read_text()
            exposure = (d / "exposure.jsonl").read_text()
            line = json.loads(exposure.splitlines()[0])
            (other / "learn.jsonl").write_text(primer + json.dumps(line) + "\n")
            (other / "exposure.jsonl").write_text(exposure)
            with self.assertRaisesRegex(ValueError, "primer"):
                rep.load_period(other, rep.DEV)

    def test_complete_mixed_phase(self):
        result = rep.pair_summary(
            [(rep.DATA / "ram-reference", rep.DEV)],
            [(rep.DATA / "light", rep.DEV)],
            rep.DEV,
        )
        self.assertTrue(result["comparable"])
        self.assertFalse(result["passed_rate"])
        for arm in result["arms"].values():
            self.assertEqual(arm["coding"]["requests"], 3)
            self.assertEqual(len(arm["cold_after_primer"]), 1)
            self.assertEqual(len(arm["long_by_reuse"]), 3)
            self.assertEqual(
                sum(g["requests"] for g in arm["long_by_reuse"].values()), 6
            )

    def test_locked_four_period_archive(self):
        report = rep.heldout()
        self.assertTrue(report["comparable"])
        self.assertEqual([row["id"] for row in report["cases"]], rep.ORDER)
        self.assertEqual(report["identical_decode_counters"], 12)
        self.assertFalse(report["passed_rate"])
        self.assertEqual(report["wins"]["median_decode_tokens_s"], 12)
        for arm in report["arms"].values():
            self.assertEqual(arm["coding"]["requests"], 12)
            self.assertEqual(arm["long_all"]["requests"], 24)
            self.assertEqual(
                [r["workload"] for r in arm["cold_after_primer"]], ["h01", "h03"]
            )

    def test_refuse_changed_lock(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "plan.json").write_bytes(
                (rep.DATA / "heldout/plan.json").read_bytes()
            )
            (path / "lock.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "server lock"):
                rep.validate_lock(path)

    def test_pooled_measurements(self):
        v = rep.overlap()
        self.assertEqual(v["barrier"]["read_overlap"], 0.0)
        self.assertAlmostEqual(v["early"]["read_overlap"], 0.597333, places=5)
        self.assertEqual(v["early"]["requests"], 6)
        w = rep.cycles()
        self.assertEqual(w["d09"]["cycles"], 45)
        self.assertAlmostEqual(
            w["d09"]["budget_ms_per_cycle"], 127000 / 31 / 45, places=6
        )


if __name__ == "__main__":
    unittest.main()
