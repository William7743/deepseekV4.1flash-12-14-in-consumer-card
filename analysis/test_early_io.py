"""Check causal comparisons, I/O accounting and refusal of corrupt evidence."""
from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path
import shutil

from early_io import DATA, audit, check_io, compare


class EarlyTests(unittest.TestCase):
    def test_complete_record(self):
        primary, extra = audit()
        self.assertEqual(len(primary["records"]), 6)
        self.assertEqual(len(extra["records"]), 4)
        comparison = extra["comparisons"]["base_to_flow"]["code"]
        self.assertFalse(comparison["comparable"])
        self.assertNotIn("rate_change_pct", comparison)

    def test_primary(self):
        study = compare()
        self.assertEqual(len(study["records"]), 6)
        self.assertEqual(len(study["comparisons"]), 3)
        timing = study["comparisons"]["late_to_new"]
        self.assertFalse(timing["differences"])
        self.assertEqual(timing["code"]["new"]["requests"], 2)
        self.assertEqual(timing["long"]["new"]["requests"], 4)
        self.assertEqual(timing["return"]["new"]["requests"], 2)
        self.assertFalse(timing["passes_all"])
        self.assertTrue(all(not p["differences"] for p in study["comparisons"].values()))

    def test_matching_control(self):
        result = compare(study=69)
        self.assertIn("late_to_flow", result["comparisons"])
        self.assertFalse(result["comparisons"]["late_to_flow"]["differences"])
        self.assertEqual(result["comparisons"]["base_to_flow"]["differences"],
                         [(3, "code", 1, ["text_sha256"])])
        self.assertFalse(result["comparisons"]["base_to_flow"]["passes_all"])
        self.assertEqual(result["comparisons"]["late_to_flow"]["code"]["new"]["requests"], 1)

    def test_incomplete_io(self):
        raw = (DATA/"q1xnew"/"events.txt").read_text()
        log = check_io(raw, "new")
        self.assertGreater(log["early_reads"], 0)
        for key in ("rejected", "submitted", "consumed", "completed", "fallback", "refused"):
            import re
            bad = re.sub(r"\b" + key + r"=\d+",key+"=999999",raw)
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_io(bad,"new")

    def test_wrong_timing_arm(self):
        with self.assertRaises(ValueError):
            check_io((DATA/"q1xnew"/"events.txt").read_text(), "late")
        with self.assertRaises(ValueError):
            check_io((DATA/"q1xlate"/"events.txt").read_text(), "new")

    def test_changed_text_or_cache_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "logs"
            shutil.copytree(DATA, data)
            path = data/"q1xnew"/"exposure.jsonl"
            orig = list(map(json.loads,path.read_text().splitlines()))
            other = deepcopy(orig)
            other[0]["text_sha256"] = "0"*64
            path.write_text("".join(json.dumps(p)+"\n" for p in other))
            result = compare(data)["comparisons"]["late_to_new"]
            self.assertTrue(result["differences"])
            self.assertFalse(result["passes_all"])
            orig[0]["cached_tokens"] = 1
            path.write_text("".join(json.dumps(p)+"\n" for p in orig))
            with self.assertRaises(ValueError):
                compare(data)


if __name__=="__main__":
    unittest.main()
