import copy
import json
import math
import unittest
from pathlib import Path

from compare_agentx import check_response, compare, digest

ROOT = Path(__file__).resolve().parents[1]


def sample_pair():
    return json.loads(
        (ROOT / "measurements/agentx-matched-defaults.json").read_text(encoding="utf8")
    )


class ComparisonTests(unittest.TestCase):
    def test_unmatched_inputs_are_rejected_even_if_lengths_match(self):
        pair = sample_pair()
        new = copy.deepcopy(pair["candidate"])
        new["samples"][1]["payload_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "payload_sha256"):
            compare(pair["reference"], new)

    def test_key_order_is_ignored_but_array_order_matters(self):
        request = {"a": 1, "messages": ["hi", "ok"]}
        self.assertEqual(digest(request), digest(dict(reversed(list(request.items())))))
        self.assertNotEqual(digest(request), digest({"a": 1, "messages": ["ok", "hi"]}))

    def test_default_sampling_text_change_is_visible(self):
        pair = sample_pair()
        report = compare(pair["reference"], pair["candidate"])
        self.assertFalse(report["all_text_hashes_equal"])

    def test_archived_measurements(self):
        for file in (ROOT / "measurements").glob("agentx-matched-*.json"):
            report = json.loads(file.read_text(encoding="utf8"))
            self.assertEqual(compare(report["reference"], report["candidate"]), report)
            for name in ("reference", "candidate"):
                rows, results = report[name]["samples"], report[name]["summary"]
                self.assertEqual(len(rows), 3)
                self.assertEqual(
                    [r["phase"] for r in rows], ["warmup", "profiling", "profiling"]
                )
                self.assertEqual(
                    [r["usage_prompt_tokens"] for r in rows], [462, 399, 399]
                )
                self.assertEqual(
                    [r["usage_completion_tokens"] for r in rows], [1, 25, 24]
                )
                self.assertEqual(
                    [r["usage_prompt_cache_read_tokens"] for r in rows], [0, 1, 395]
                )
                for field in (
                    "inter_token_latency",
                    "time_to_first_token",
                    "request_latency",
                ):
                    self.assertAlmostEqual(
                        results[field], sum(r[field] for r in rows[1:]) / 2
                    )
                self.assertTrue(
                    math.isclose(
                        49 / results["benchmark_duration"],
                        results["output_token_throughput"],
                        rel_tol=0.001,
                    )
                )

    def test_greedy_repeat_matches_across_runs(self):
        data = []
        for key in ("greedy", "repeat"):
            path = ROOT / "measurements" / f"agentx-matched-{key}.json"
            report = json.loads(path.read_text(encoding="utf8"))
            self.assertTrue(report["all_text_hashes_equal"])
            for name in ("reference", "candidate"):
                data.append(
                    [
                        (r["payload_sha256"], r["text_sha256"])
                        for r in report[name]["samples"]
                    ]
                )
        for sample in data[1:]:
            self.assertEqual(sample, data[0])

    def test_incomplete_sse(self):
        raw = {
            "status": 200,
            "metadata": {},
            "payload": {"max_completion_tokens": 24},
            "responses": [],
        }
        with self.assertRaisesRegex(ValueError, "Missing final"):
            check_response(raw, 399, 24)
