"""Reproduce the public requests used in the two early-read studies."""
import json
from pathlib import Path
import unittest
from compare_agentx import digest
import first_trials


class Workloads(unittest.TestCase):
    def test_published_requests(self):
        cases = ["q01","q02","q03"]
        root = Path(__file__).resolve().parents[1] / "measurements/early-io"
        jobs = first_trials.workloads(cases, None, None)
        self.assertEqual(set(jobs),set(cases))
        for name, tag in zip(cases, ("q1xnew","q2xnew","r3xflow")):
            body, = jobs[name]
            logged = json.loads((root/tag/"exposure.jsonl").read_text().splitlines()[0])
            self.assertEqual(digest(body),logged["payload_sha256"])
            self.assertEqual(body["temperature"],0)
            self.assertEqual(body["seed"],42)
            self.assertEqual(body["max_tokens"],128)
            self.assertFalse(body["cache_prompt"])
            self.assertTrue(body["stream"])

    def test_reject_unknown_case(self):
        with self.assertRaises(ValueError):
            first_trials.workloads(["q04"], None, None)


if __name__=="__main__":
    unittest.main()
