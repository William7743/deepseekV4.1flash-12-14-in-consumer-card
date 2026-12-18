import csv
import tempfile
import unittest
from pathlib import Path

from twin_kernel import FIELDS, GROUPS, MODES, summarize_twin_kernel


class TwinKernelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.csv"
        self.rows = []
        for blocks, n, mapped in GROUPS:
            for mode in MODES:
                self.rows.append(
                    [
                        blocks,
                        n,
                        mapped,
                        mode,
                        2 * n * (2304 if blocks == 20 else 5120),
                        0,
                        100 / (mode + 1),
                        110,
                    ]
                )

    def write(self):
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(self.rows)

    def test_summary(self):
        self.write()
        result = summarize_twin_kernel(self.path)
        self.assertEqual(len(result["groups"]), 28)
        self.assertEqual(len(result["mode1_ranges"]), 4)
        self.assertEqual(result["groups"][0]["speedup"][1], 2)
        self.assertEqual(result["optimized_only"], sum(r[4] for r in self.rows if r[3]))

    def test_missing_duplicate_and_order(self):
        original = self.rows[:]
        for rows in (
            original[:-1],
            [original[0]] + original[:-1],
            [original[1], original[0]] + original[2:],
        ):
            self.rows = rows
            self.write()
            with self.assertRaises(ValueError):
                summarize_twin_kernel(self.path)

    def test_invalid_values(self):
        for column, value in ((4, 0), (5, 1), (6, "nan"), (6, 0), (6, 111), (7, "inf")):
            with self.subTest(column=column, value=value):
                original = self.rows[0][column]
                self.rows[0][column] = value
                self.write()
                with self.assertRaises(ValueError):
                    summarize_twin_kernel(self.path)
                self.rows[0][column] = original


if __name__ == "__main__":
    unittest.main()
