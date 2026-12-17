import csv
from pathlib import Path
import sys
import tempfile
import unittest
import agent_history as history

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/mupti"))
from agent_rewrite_frames import count_undated


class HistoryTests(unittest.TestCase):
    def test_replies(self):
        records = list(history.edits())
        self.assertEqual(len(records), 10)
        self.assertEqual({r["tokens"] for r in records}, {113, 176})
        by_copy = [r for r in records if r["label"] == "copy5"]
        self.assertTrue(all(r["reduction_percent"] > 0 for r in by_copy))

    def test_profiles(self):
        reports = list(history.traces())
        self.assertEqual([r["target_graphs"] for r in reports], [36, 24, 32, 21, 16, 13])
        self.assertEqual([r["undated_copies"] for r in reports], [0, 0, 0, 0, 53, 100])
        self.assertEqual(sum(r["records"] for r in reports), 226235)

    def test_rejected_draft_cannot_disappear(self):
        d = history.HERE/"mupti"
        with (d/"21.csv").open() as f:
            data = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
        reply = history.rows(d/"21-profile.jsonl")[0]
        reply["draft_tokens"] -= 1
        with self.assertRaises(ValueError):
            history.groups(data, reply, 16)

    def test_allow_only_known_missing_copy_times(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"raw"
            f.write_text("1\t0\t0\t2\t17\t2\t42\tcopy\n")
            self.assertEqual({"2": 42}, count_undated(f, {1: 1})["undated_bytes"])
            for bad in ({10: 1}, {1: 2}):
                with self.assertRaises(ValueError):
                    count_undated(f, bad)
            f.write_text("1\t3\t1\t2\t17\t2\t42\tcopy\n")
            with self.assertRaises(ValueError):
                count_undated(f, {1: 1})
