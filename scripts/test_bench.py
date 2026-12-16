import io
import json
import unittest
from unittest.mock import Mock, patch

import bench


def sse(data):
    return b"data: " + json.dumps(data).encode() + b"\n"


def reply(usage=None):
    events = [
        sse({"choices": [{"delta": {"role": "assistant"}}]}),
        sse({"choices": [{"delta": {"content": "a"}}]}),
        sse({"choices": [{"delta": {"content": "b"}}]}),
    ]
    if usage is not None:
        events.append(sse({"choices": [], "usage": usage}))
    return events + [b"data: [DONE]\n"]


def client_for(usage, status=200):
    response = io.BytesIO(b"".join(reply(usage)))
    response.status = status
    client = Mock()
    client.getresponse.return_value = response
    return client


def usage(cached=0, generated=2):
    return {
        "completion_tokens": generated,
        "prompt_tokens": 34,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


class CounterTest(unittest.TestCase):
    def test_without_pid(self):
        self.assertEqual(bench.ReadCounter(None)(), 0)
        with self.assertRaises(ValueError):
            bench.ReadCounter(0)

    def test_io(self):
        stat = "57 (a b)c) " + " ".join(["S"] + ["0"] * 18 + ["312", "0"])
        with patch.object(
            bench.Path,
            "read_text",
            side_effect=[
                stat,
                "rchar: 9\nread_bytes: 2048\n",
                stat,
                "read_bytes: 5",
                stat,
            ],
        ):
            reader = bench.ReadCounter(57)
            self.assertEqual(reader(), 2048)
            with self.assertRaises(ValueError):
                reader()
        with patch.object(
            bench.Path,
            "read_text",
            side_effect=[stat, "read_bytes: 4", stat.replace("312", "555")],
        ):
            reader = bench.ReadCounter(57)
            with self.assertRaises(ValueError):
                reader()


class StreamingTests(unittest.TestCase):
    def test_empty_role_and_final_usage_are_not_tokens(self):
        ts, text, counts, _ = bench.stream(reply(usage()), iter([1.0, 1.25]).__next__)
        self.assertEqual(ts, [1.0, 1.25])
        self.assertEqual(text, "ab")
        self.assertEqual(counts, usage())

    def test_missing_usage_or_done(self):
        for lines in [reply(), reply(usage())[:-1]]:
            with self.assertRaises(ValueError):
                bench.stream(lines, iter([1.0, 1.25]).__next__)

    def test_cache_reuse_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "prompt reuse"):
            bench.run(client_for(usage(cached=1)), {"max_tokens": 2})

    def test_chunk_count_is_checked_separately_from_length(self):
        with self.assertRaisesRegex(ValueError, "Text events"):
            bench.run(client_for(usage(generated=3)), {"max_tokens": 3})

    def test_missing_count_and_http_failure(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            bench.run(client_for({"completion_tokens": 2}), {"max_tokens": 2})
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            bench.run(client_for(usage(), status=503), {"max_tokens": 2})

    def test_elapsed_time(self):
        for times in ([1.0, 1.0], [1.0, 0.9], [1.0, float("nan")]):
            with patch.object(bench, "stream", return_value=(times, "ab", usage(), {})):
                with patch.object(bench.time, "perf_counter", return_value=0.5):
                    with self.assertRaisesRegex(ValueError, "elapsed time"):
                        bench.run(client_for(usage()), {"max_tokens": 2})

    def test_valid_client_measurement(self):
        events = ([1.0, 1.25], "ab", usage(), {"draft_n": 2, "draft_n_accepted": 1})
        with patch.object(bench, "stream", return_value=events):
            with patch.object(bench.time, "perf_counter", return_value=0.5):
                out = bench.run(client_for(usage()), {"max_tokens": 2})
        self.assertEqual((out["ttft_s"], out["gaps_ms"]), (0.5, [250.0]))
        self.assertEqual((out["tokens_per_s"], out["accepted"]), (4, 1))

    def test_grouping_and_nearest_rank(self):
        rows = [
            {"mean_client_itl_ms": i + 1, "gaps_ms": list(range(i * 4 + 1, i * 4 + 5))}
            for i in range(5)
        ]
        for n in [1, 2, 4]:
            self.assertEqual(bench.report_groups(rows[:n]), [("all", rows[:n])])
        self.assertEqual(bench.report_groups(rows)[1], ("last four", rows[1:]))
        self.assertEqual(bench.summarize(rows), (3, 19))


if __name__ == "__main__":
    unittest.main()
