import unittest
from summarize import nearest_rank, summarize, valid


class SummaryTests(unittest.TestCase):
    def row(self, i, gaps=(10, 20, 30)):
        gaps = [10 + i, 20 + i, 30 + i] + [20 + i] * 28
        from itertools import accumulate

        return {
            "profile": "test",
            "idx": i,
            "prompt_tokens": 34,
            "cached_tokens": 0,
            "completion_tokens": 32,
            "gaps_ms": gaps,
            "timestamps_relative_s": [0.0] + [t / 1000 for t in accumulate(gaps)],
            "mean_client_itl_ms": 20 + i,
            "ttft_s": 1,
            "tokens_per_s": 2 + i,
            "output_sha256": "a" * 64,
            "runs_text_sha256": "a" * 64,
        }

    def test_nearest_rank(self):
        self.assertEqual(nearest_rank([1, 2, 3, 4], 0.95), 4)

    def test_valid_summary(self):
        s = summarize([self.row(1), self.row(3)])
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["median_request_mean_itl_ms"], 22)
        self.assertEqual(s["pooled_gap_p95_ms"], 23)

    def test_rejects_wrong_token_counts(self):
        r = self.row(1)
        r["cached_tokens"] = 1
        with self.assertRaises(ValueError):
            valid([r])

    def test_rejects_hash_mismatch(self):
        r = self.row(1)
        r["runs_text_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            valid([r])

    def test_rejects_wrong_gap_count(self):
        r = self.row(1)
        r["gaps_ms"] = [10]
        with self.assertRaises(ValueError):
            valid([r])


if __name__ == "__main__":
    unittest.main()
