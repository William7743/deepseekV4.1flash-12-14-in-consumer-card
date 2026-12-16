import json
import unittest
from bench import stream


def sse(data):
    return b"data: " + json.dumps(data).encode() + b"\n"


class StreamingTests(unittest.TestCase):
    def test_empty_role_and_final_usage_are_not_tokens(self):
        lines = [
            sse({"choices": [{"delta": {"role": "assistant"}}]}),
            sse({"choices": [{"delta": {"content": "a"}}]}),
            sse({"choices": [{"delta": {"content": "b"}}]}),
            sse({"choices": [], "usage": {"completion_tokens": 2}}),
            b"data: [DONE]\n",
        ]
        ts, text, usage, _ = stream(lines, iter([1.0, 1.25]).__next__)
        self.assertEqual(ts, [1.0, 1.25])
        self.assertEqual(text, "ab")
        self.assertEqual(usage["completion_tokens"], 2)

    def test_rejects_partial(self):
        with self.assertRaises(ValueError):
            stream([sse({"choices": []})])


if __name__ == "__main__":
    unittest.main()
