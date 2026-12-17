"""Focused offline checks for the tier report."""

import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tier_report import DATA, analyze, read_tiers


class TierReportTests(unittest.TestCase):
    def test_gpu(self):
        result = analyze(["tier-gpu"])
        self.assertTrue(result["comparable"])
        report = result["profiles"]["tier-gpu"]
        self.assertGreater(report["cold_d01_tokens_s"], 0)
        self.assertEqual(set(report["median_long_tokens_s_by_index"]), {"1", "2"})
        self.assertAlmostEqual(report["first_primer_end"]["used_mib"], 80.875)
        self.assertLessEqual(
            report["first_code"]["tiled_gib"], report["first_code"]["duplicate_gib"]
        )

    def test_invalid_tiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiers.csv"
            with (DATA / "tier-gpu" / "tiers.csv").open(
                newline="", encoding="utf-8"
            ) as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            for field, value in (
                ("rows", "-1"),
                ("active_bytes", "1"),
                ("ms", "nan"),
                ("failed", "1"),
                ("tiled_pages", "999999999"),
            ):
                with self.subTest(field=field):
                    changed = [dict(r) for r in rows]
                    changed[0][field] = value
                    with path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(changed)
                    with self.assertRaises(ValueError):
                        read_tiers(path)

    def test_order_and_comparability(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            shutil.copytree(DATA / "tier-gpu", base / "a")
            shutil.copytree(DATA / "tier-gpu", base / "b")
            path = base / "b" / "exposure.jsonl"
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            rows[0]["text_sha256"] = "0" * 64
            path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
            self.assertFalse(analyze(["a", "b"], base)["comparable"])
            rows[0], rows[1] = rows[1], rows[0]
            path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze(["a", "b"], base)


if __name__ == "__main__":
    unittest.main()
