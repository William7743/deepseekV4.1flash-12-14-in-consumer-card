import unittest

from fresh_compute_cases import CASES, payload


class FreshComputeCasesTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(set(CASES), {"k01", "k02", "k03"})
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
        for key, language in zip(("k01", "k02", "k03"), ("Python", "Rust", "Go")):
            with self.subTest(key=key):
                prompt = CASES[key]
                self.assertTrue(prompt.startswith(f"Write {language} code"))
                # Word count is a rough proxy for model tokens in these English prompts.
                self.assertTrue(40 <= len(prompt.split()) <= 60)
                self.assertEqual(len(prompt.split(". ")), len(set(prompt.split(". "))))

    def test_independent_payloads(self):
        first = payload("k01")
        first["messages"][0]["content"] = "changed"
        first["stream_options"]["include_usage"] = False
        self.assertEqual(payload("k01")["messages"][0]["content"], CASES["k01"])
        self.assertTrue(payload("k02")["stream_options"]["include_usage"])

    def test_invalid_id(self):
        with self.assertRaises(KeyError):
            payload("missing")


if __name__ == "__main__":
    unittest.main()
