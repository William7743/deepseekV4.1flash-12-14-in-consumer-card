import math
import unittest

import hybrid
import assignment


class HybridTests(unittest.TestCase):
    def test_expert_assignment(self):
        groups = assignment.grouped()
        self.assertEqual(len(groups[54, 0]), 4)
        self.assertEqual(len(groups[54, 1]), 4)
        self.assertEqual(sum(r["read_bytes"] for r in groups[54, 0]), 0)
        self.assertEqual(
            tuple(round(v, 2) for v in hybrid.summarize(groups[54, 0])),
            (83.85, 194.44, 12.01),
        )

    def test_all_records(self):
        groups = hybrid.read_groups()
        self.assertEqual(sum(map(len, groups.values())), 50)
        for name, rows in groups.items():
            for row in rows:
                self.assertEqual(len(hybrid.intervals(row)), 31, name)
                self.assertLessEqual(row["accepted"], row["draft_tokens"], name)

    def test_two_variants(self):
        groups = hybrid.read_groups()
        for name, values in (
            ("staged-xy", (83.96, 207.10, 11.92)),
            ("rebuild-xy", (81.65, 209.02, 12.32)),
        ):
            rows = groups[name]
            self.assertEqual([r["task"] for r in rows], list("XYXYXYXY"))
            self.assertEqual(
                tuple(round(x, 2) for x in hybrid.summarize(rows[-4:])), values
            )

    def test_bad_clock(self):
        row = hybrid.read_groups()["rebuild-xy"][0]
        for timestamps in ([math.nan] * 32, [1.0] * 32, list(range(32, 0, -1))):
            with self.assertRaises(ValueError):
                hybrid.intervals(dict(row, timestamps_relative_s=timestamps))

    def test_six_expert_microbench(self):
        log = (hybrid.ROOT / "measurements/q2-musa.txt").read_text(encoding="utf8")
        self.assertEqual(log.count("err=0 unequal=0/"), 12)
        self.assertEqual(log.count(" E=6 "), 2)
