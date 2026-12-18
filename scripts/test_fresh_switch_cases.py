"""Offline contract checks for the fresh switch workload."""

import unittest

import fresh_switch_cases


class FreshSwitchCasesTest(unittest.TestCase):
    def test_cases_and_lengths(self):
        self.assertEqual(list(fresh_switch_cases.CASES), [f"u{i:02}" for i in range(1, 5)])
        prompts = list(fresh_switch_cases.CASES.values())
        self.assertEqual(len(set(prompts)), 4)
        for prompt in prompts:
            self.assertEqual(prompt.strip(), prompt)
            self.assertIn("Return code only.", prompt)
        counts = [len(p.split()) for p in prompts]
        self.assertTrue(all(30 <= n < 50 for n in counts[:2]))
        self.assertTrue(all(55 <= n < 100 for n in counts[2:]))

    def test_payload_contract(self):
        for key, prompt in fresh_switch_cases.CASES.items():
            with self.subTest(case_id=key):
                self.assertEqual(fresh_switch_cases.payload(key), {
                    "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 128,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "cache_prompt": False,
                })

    def test_fresh_payload_and_unknown_id(self):
        request = fresh_switch_cases.payload("u01")
        request["messages"][0]["content"] = "changed"
        request["stream_options"]["include_usage"] = False
        fresh = fresh_switch_cases.payload("u01")
        self.assertEqual(fresh["messages"][0]["content"], fresh_switch_cases.CASES["u01"])
        self.assertTrue(fresh["stream_options"]["include_usage"])
        with self.assertRaises(KeyError):
            fresh_switch_cases.payload("missing")


if __name__ == "__main__":
    unittest.main()
