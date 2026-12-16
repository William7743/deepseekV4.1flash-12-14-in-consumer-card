import unittest
from unittest.mock import patch

import decode_matched as matched


class MatchedDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = {r["task"]: r for f in ["live-repeat.jsonl", "eg-long.jsonl"]
                    for r in matched.load(matched.DATA / "tensor" / f)}

    def short(self):
        return matched.checked(matched.FOLDER / "short.jsonl", [11, 3, 0, 7], ["X", "Y"], self.refs)

    def test_full_block(self):
        rows = self.short()
        self.assertEqual(len(rows), 32)
        self.assertEqual({r["read_total_bytes"] for r in rows}, {0})
        self.assertEqual([r["mode"] for r in rows[::2]], matched.ORDER)
        self.assertAlmostEqual(matched.tpot(rows[0]), 66.69, places=2)

    def test_intervals(self):
        rows = matched.checked(matched.FOLDER / "coding.jsonl", [11, 3, 7], ["intervals"], self.refs)
        self.assertEqual(len(rows), 16)
        self.assertEqual(sum(r["read_decode_bytes"] for r in rows), 446464)

    def test_reject_invalid_trials(self):
        for field, value in (("mode", 0), ("round", 7), ("warmup", False), ("accepted", 0),
                             ("output_sha256", "bad"), ("timestamps_relative_s", [1, 2]), ("cached_tokens", 3)):
            data = matched.load(matched.FOLDER / "short.jsonl")
            data[0][field] = value
            with self.subTest(field=field), patch.object(matched, "load", return_value=data):
                with self.assertRaises(ValueError):
                    self.short()


if __name__ == "__main__":
    unittest.main()
