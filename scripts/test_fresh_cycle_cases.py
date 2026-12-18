"""Local checks for independent fresh conversation requests."""

import unittest

from fresh_cycle_cases import CASES, payload


class FreshCycleCasesTest(unittest.TestCase):
    def test_case_ids(self):
        self.assertEqual(list(CASES), ["v01", "v02", "v03", "v04"])

    def test_distinct_prompts(self):
        self.assertEqual(len(set(CASES.values())), 4)
        for prompt in CASES.values():
            self.assertTrue(prompt.isascii())
            self.assertIn("tests", prompt)
            self.assertTrue(prompt.endswith("Return code only."))

    def test_request_settings(self):
        for case_id in CASES:
            with self.subTest(case_id=case_id):
                request = payload(case_id)
                self.assertEqual(request["model"], "DeepSeek-V4.1-Flash-1214-Q2_K_S")
                self.assertEqual(request["messages"], [{"role": "user", "content": CASES[case_id]}])
                self.assertEqual(request["temperature"], 0.0)
                self.assertEqual(request["seed"], 42)
                self.assertEqual(request["max_tokens"], 128)
                self.assertIs(request["stream"], True)
                self.assertEqual(request["stream_options"], {"include_usage": True})
                self.assertIs(request["cache_prompt"], False)

    def test_requests_are_independent(self):
        first = payload("v01")
        first["messages"][0]["content"] = "changed"
        first["stream_options"]["include_usage"] = False
        second = payload("v01")
        self.assertEqual(second["messages"][0]["content"], CASES["v01"])
        self.assertIs(second["stream_options"]["include_usage"], True)
        self.assertEqual(payload("v02")["messages"][0]["content"], CASES["v02"])

    def test_unknown_case(self):
        with self.assertRaises(KeyError):
            payload("missing")


if __name__ == "__main__":
    unittest.main()
