"""Contract checks for the fixed coding workload."""
import json
import unittest

import first_cases


class FirstCasesTest(unittest.TestCase):
    def test_case_ids_and_distinct_prompts(self):
        self.assertEqual(list(first_cases.DEV), [f"d{i:02}" for i in range(1, 13)])
        self.assertEqual(list(first_cases.HELDOUT), [f"h{i:02}" for i in range(1, 13)])
        prompts = [*first_cases.DEV.values(), *first_cases.HELDOUT.values()]
        self.assertEqual(len(set(prompts)), 24)
        self.assertTrue(all(isinstance(p, str) and p.strip() == p for p in prompts))

    def test_length_groups(self):
        # Word counts are a portable sanity check, not model token counts.
        for split in (first_cases.DEV, first_cases.HELDOUT):
            counts = [len(p.split()) for p in split.values()]
            self.assertTrue(all(30 <= n < 50 for n in counts[:4]))
            self.assertTrue(all(50 <= n < 110 for n in counts[4:8]))
            self.assertTrue(all(110 <= n < 240 for n in counts[8:]))

    def test_payload_contract(self):
        for split in (first_cases.DEV, first_cases.HELDOUT):
            for key, prompt in split.items():
                with self.subTest(case_id=key):
                    expected = {
                        "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "seed": 42,
                        "max_tokens": 128,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "cache_prompt": False,
                    }
                    self.assertEqual(json.loads(json.dumps(first_cases.payload(key))), expected)

    def test_payload_is_fresh(self):
        a = first_cases.payload("d01")
        a["messages"][0]["content"] = "changed"
        a["stream_options"]["include_usage"] = False
        b = first_cases.payload("d01")
        self.assertEqual(b["messages"][0]["content"], first_cases.DEV["d01"])
        self.assertTrue(b["stream_options"]["include_usage"])

    def test_unknown_id(self):
        with self.assertRaises(KeyError):
            first_cases.payload("missing")


if __name__ == "__main__":
    unittest.main()
