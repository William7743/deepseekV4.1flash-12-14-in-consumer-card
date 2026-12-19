import unittest

from fresh_reserve_cases import CASES, payload


class FreshReserveCasesTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(set(CASES), {"y01", "y02", "y03"})
        for key in CASES:
            with self.subTest(key=key):
                self.assertEqual(payload(key), {
                    "model": "DeepSeek-V4.1-Flash-1214-Q2_K_S",
                    "messages": [{"role": "user", "content": CASES[key]}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 128,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "cache_prompt": False,
                })

    def test_prompt_diversity(self):
        self.assertEqual(len(set(CASES.values())), 3)
        for key, language in zip(("y01", "y02", "y03"), ("Python", "Rust", "Go")):
            with self.subTest(key=key):
                prompt = CASES[key]
                self.assertTrue(prompt.startswith(f"Write {language} code"))
                self.assertTrue(48 <= len(prompt.split()) <= 58)
                self.assertIn("tests", prompt)
                self.assertTrue(prompt.endswith("Return code only."))

    def test_independent_payloads(self):
        first = payload("y01")
        first["messages"][0]["content"] = "changed"
        first["stream_options"]["include_usage"] = False
        for key in CASES:
            self.assertEqual(payload(key)["messages"][0]["content"], CASES[key])
            self.assertTrue(payload(key)["stream_options"]["include_usage"])

    def test_invalid_id(self):
        with self.assertRaises(KeyError):
            payload("missing")


if __name__ == "__main__":
    unittest.main()
