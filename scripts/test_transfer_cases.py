"""Local contract checks for the transfer workload."""

import unittest

import transfer_cases


class TransferCasesTest(unittest.TestCase):
    def test_cases_and_lengths(self):
        self.assertEqual(list(transfer_cases.CASES), [f"n{i:02}" for i in range(1, 7)])
        prompts = list(transfer_cases.CASES.values())
        self.assertEqual(len(set(prompts)), 6)
        for prompt in prompts:
            self.assertEqual(prompt.strip(), prompt)
            self.assertIn("Return code only.", prompt)
        # Word counts are a portable proxy, not tokenizer measurements.
        counts = [len(p.split()) for p in prompts]
        self.assertTrue(all(30 <= n < 50 for n in counts[:2]))
        self.assertTrue(all(55 <= n < 90 for n in counts[2:4]))
        self.assertTrue(all(110 <= n < 180 for n in counts[4:]))

    def test_payload_contract(self):
        for key, prompt in transfer_cases.CASES.items():
            with self.subTest(case_id=key):
                self.assertEqual(
                    transfer_cases.payload(key),
                    {
                        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "seed": 42,
                        "max_tokens": 128,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "cache_prompt": False,
                    },
                )

    def test_fresh_payload_and_unknown_id(self):
        request = transfer_cases.payload("n01")
        request["messages"][0]["content"] = "changed"
        request["stream_options"]["include_usage"] = False
        fresh = transfer_cases.payload("n01")
        self.assertEqual(fresh["messages"][0]["content"], transfer_cases.CASES["n01"])
        self.assertTrue(fresh["stream_options"]["include_usage"])
        with self.assertRaises(KeyError):
            transfer_cases.payload("missing")


if __name__ == "__main__":
    unittest.main()
