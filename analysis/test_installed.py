import json
import unittest

from installed import DATA, load_jsonl, verify_live, groups


class TestInstalled(unittest.TestCase):
    def setUp(self):
        self.cert = json.loads(
            (DATA / "installed-checks.json").read_text(encoding="utf8")
        )
        self.control = json.loads(
            (DATA.parent / "release-checks.json").read_text(encoding="utf8")
        )
        self.records = load_jsonl(DATA / "live-engram.jsonl")

    def test_verified(self):
        a, b = verify_live(self.cert, self.records, self.control)
        self.assertEqual((a["requests"], b["requests"]), (8, 4))
        self.assertEqual(a["read_total_bytes"], 31167373312)
        self.assertEqual(b["read_total_bytes"], 0)
        self.assertAlmostEqual(b["median_decode_tokens_per_s"], 16.268, places=3)
        self.assertAlmostEqual(b["pooled_interval_p95_s"] * 1000, 141.994, places=3)

    def test_repeat(self):
        a, b = verify_live(
            self.cert, load_jsonl(DATA / "live-repeat.jsonl"), self.control
        )
        self.assertEqual(a["read_total_bytes"], 0)
        self.assertAlmostEqual(b["median_decode_tokens_per_s"], 15.84, places=2)

    def test_kv(self):
        self.cert["kv"]["same_next_piece"] = False
        with self.assertRaises(ValueError):
            verify_live(self.cert, self.records, self.control)

    def test_heldout(self):
        self.cert["held_out"][0]["output_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            verify_live(self.cert, self.records, self.control)

    def test_cold(self):
        self.records[-1]["read_total_bytes"] = 4096
        with self.assertRaises(ValueError):
            verify_live(self.cert, self.records, self.control)

    def test_device(self):
        cells = groups(DATA / "repeated-gpu.csv")
        self.assertEqual(sum(v[0] > v[1] for v in cells.values()), 3)
        self.assertEqual(sum(v[0] > v[1] for k, v in cells.items() if k[1] == 5120), 0)


if __name__ == "__main__":
    unittest.main()
