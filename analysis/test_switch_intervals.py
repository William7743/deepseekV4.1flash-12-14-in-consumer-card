"""Regression tests for the first-request-only experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

from continuation_pairs import read_jsonl, validate_row
from switch_intervals import DATA, frozen, paired, read_test, validate, verify_quota


class FirstRequest(unittest.TestCase):
    def setUp(self):
        self.r = frozen()["runs"][0]
        self.folder = DATA / self.r["tag"]
        self.rows = list(read_jsonl(self.folder / "exposure.jsonl"))

    def test_order(self):
        self.assertEqual(validate(self.rows, self.r, "exposure"), self.rows)
        for bad in (
            self.rows[1:],
            self.rows[::-1],
            self.rows * 2,
            [dict(self.rows[0], cached_tokens=1), *self.rows[1:]],
            [dict(self.rows[0], payload_sha256="a" * 64), *self.rows[1:]],
        ):
            with self.assertRaises(ValueError):
                validate(bad, self.r, "exposure")

    def test_clocks(self):
        r = self.rows[1]
        self.assertIsNone(r["restore_ms"])
        with self.assertRaises(ValueError):
            validate_row(r)
        for change in (
            dict(quota_window_ns=0),
            dict(through_body_ns=10),
            dict(issue_offset_ns=0),
            dict(restore_ms=0),
        ):
            x = [self.rows[0], dict(r, **change), self.rows[2]]
            with self.assertRaises(ValueError):
                validate(x, self.r, "exposure")
        with self.assertRaises(ValueError):
            validate([dict(self.rows[0], restore_ms=None), *self.rows[1:]], self.r, "exposure")

    def test_quota_sidecar(self):
        verify_quota(self.rows, self.folder / "exposure.quota.csv")
        x = [dict(self.rows[0], quota_window_ns=999), *self.rows[1:]]
        with self.assertRaises(ValueError):
            verify_quota(x, self.folder / "exposure.quota.csv")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "partial.csv"
            path.write_text("trial,workload,index\n")
            with self.assertRaises(ValueError):
                verify_quota(self.rows, path)

    def test_no_partial_win(self):
        for change in (dict(accepted=0), dict(text_sha256="c" * 64), dict(draft_tokens=150)):
            with self.assertRaises(ValueError):
                paired(self.rows, [dict(self.rows[0], **change), *self.rows[1:]])

    def test_complete_periods(self):
        report = read_test()
        self.assertEqual(report["matched"], {"learn": 24, "exposure": 12, "append": 2})
        self.assertEqual(len(report["cases"]), 4)
        self.assertEqual(report["groups"]["long_pair"]["trial"]["requests"], 4)
        self.assertTrue(all(report["deployment_checks"].values()))
        for c in report["cases"]:
            self.assertEqual(c["fewest_possible_cycles"], 26)
            self.assertLess(c["rate_at_fewest_cycles_holding_ms_fixed"], 31)

    def test_live(self):
        obj = frozen()
        meta = json.loads((DATA / "live34/validation.json").read_text())
        self.assertEqual(
            meta["validated_libraries"],
            {k: v for k, v in obj["parts"]["final34"].items() if not k.endswith(".sh")},
        )
        self.assertEqual(meta["restored_tokens"], 132270)
        self.assertEqual(meta["restored_bytes"], 457320868)
        self.assertTrue(meta["snapshot_byte_match"])
        for phase, n in (("learn", 6), ("exposure", 3)):
            left = list(read_jsonl(DATA / "plain34a" / (phase + ".jsonl")))[:n]
            right = list(read_jsonl(DATA / "live34" / (phase + ".jsonl")))
            self.assertEqual(len(paired(left, right)["rows"]), n)


if __name__ == "__main__":
    unittest.main()
