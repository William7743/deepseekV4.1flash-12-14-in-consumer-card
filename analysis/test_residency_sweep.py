"""Offline acceptance of the S4000 history and scheduling recordings."""

from pathlib import Path
import csv
import shutil
import tempfile
import unittest

from residency_sweep import (
    DATA,
    GRAPH,
    branches,
    compare,
    fixed_profile,
    kernel_report,
    read_jsonl,
    report,
)


class ResidencyTest(unittest.TestCase):
    def test_complete_recordings(self):
        r = report()
        self.assertEqual(r["kernels"]["checked"], 328442772)
        self.assertAlmostEqual(
            r["fixed"]["warm"]["median_decode_tokens_s"], 21.462, places=3
        )
        self.assertEqual(r["fixed"]["warm"]["requests"], 6)
        self.assertEqual(r["fixed"]["warm"]["read_gb"], 0)
        self.assertAlmostEqual(r["long-first"]["routes"]["ready_pct"], 30.76, places=2)
        self.assertAlmostEqual(r["code-first"]["routes"]["ready_pct"], 89.51, places=2)
        for order in ("long-first", "code-first"):
            for i in r[order]["history"]:
                self.assertEqual(i["retained_pairs"], 4)
                self.assertTrue(all(v < 0 for v in i["paired_itl_delta_ms"]))
        self.assertEqual(
            r["code-first"]["joint-check"]["without_build_pair"]["w4p67base"][
                "requests"
            ],
            3,
        )

    def test_branch_mismatch(self):
        for key, bad in (
            ("cached_tokens", 132159),
            ("text_sha256", "e" * 64),
            ("through_body_ns", 0),
            ("slot_read_bytes", 4096),
            ("restore_ms", 0),
        ):
            rows = list(read_jsonl(DATA / "long-first/branches.jsonl"))
            rows[8][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                branches(rows)

    def test_filter_whole_pair(self):
        rows = list(read_jsonl(DATA / "code-first/graph-check.jsonl"))
        rows[0]["read_bytes"] = 4096
        pair = compare(rows, GRAPH)[0]
        self.assertEqual(pair["retained_pairs"], 3)
        self.assertEqual(pair["all"][GRAPH[0]]["requests"], 4)
        rows[2]["draft_tokens"] += 1
        with self.assertRaises(ValueError):
            compare(rows, GRAPH)
        with self.assertRaises(ValueError):
            compare(rows[:-1], GRAPH)

    def test_kernel_mismatch(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p) / "kernels"
            shutil.copytree(DATA / "kernels", root)
            f = root / "adapt-1.csv"
            with f.open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            rows[0]["differences"] = "1"
            with f.open("w", encoding="utf8", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(ValueError):
                kernel_report(root)

    def test_fixed_uses_matching_reference(self):
        ref = next(
            r
            for r in read_jsonl(DATA.parent / "decode/proposals/coding.jsonl")
            if r["round"] >= 37 and r["mode"] == 4
        )
        ref["input_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            fixed_profile(DATA / "fixed", ref)

    def test_prefetch_accounting(self):
        with (DATA / "expert-hints.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 60)
        for r in rows:
            issued, used, steps, k = map(
                int, (r["issued"], r["useful"], r["scored_forwards"], r["k"])
            )
            self.assertEqual(issued, steps * 39 * k)
            self.assertEqual(
                (issued - used) * 3 * 3870720, int(r["unused_bytes_upper"])
            )
            self.assertLessEqual(used, int(r["actual"]))


if __name__ == "__main__":
    unittest.main()
