"""Test the single-slot switch client without a running model."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

from agentx_pair import send
from continuation import MODEL
import switch_trials as run


class SwitchTest(unittest.TestCase):
    def test_first_counter_only_for_first_content(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": ""}}]},
            {"choices": [{"delta": {"content": "one"}}]},
            {"choices": [{"delta": {"content": "two"}}]},
            {"usage": {"prompt_tokens": 1, "completion_tokens": 2}},
        ]
        stream = io.BytesIO(("".join("data: " + json.dumps(x) + "\n\n" for x in events)
                             + "data: [DONE]\n\n").encode())
        stream.status = 200
        seen = []
        with patch("agentx_pair.http.client.HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = stream
            _, row, reply = send(18082, {}, on_first_text=lambda: seen.append(stream.tell()))
        self.assertEqual(reply, "onetwo")
        self.assertEqual(len(seen), 1)
        self.assertIn(b"one", stream.getvalue()[:seen[0]])
        self.assertNotIn(b"two", stream.getvalue()[:seen[0]])
        self.assertEqual(row["events"], 2)

    def test_preflight_and_guards(self):
        for schedule in ([], ["L"], ["?", "C"]):
            with self.assertRaises(ValueError):
                run.workloads(schedule, None, None)
        cases = run.workloads(["C", "P", "S", "X"], None, None)
        self.assertEqual(set(cases), {"C", "P", "S", "X"})
        for key, (payload,) in cases.items():
            self.assertIs(payload["cache_prompt"], False)
            row = dict(events=128, prompt_tokens=55, completion_tokens=128,
                       content_ns=list(range(1, 129)), cached_tokens=0)
            run.check_usage(key, row, payload)
            with self.assertRaises(ValueError):
                run.check_usage(key, dict(row, cached_tokens=1), payload)
            with self.assertRaises(ValueError):
                run.check_usage(key, dict(row, events=0), payload)
            with self.assertRaises(ValueError):
                run.check_usage("L", row, payload)

    def test_restores_once_and_counts_request_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(schedule="L,C", pid=1, port=18082, timeout=120,
                                   allow_ram_cache=False, faults=root/"counts.csv",
                                   epoch=100, cases=root/"requests", out=root/"results",
                                   slot=root/"slot.bin")
            args.slot.write_bytes(b"test")
            payload = dict(model=MODEL, temperature=0, seed=42, stream=True,
                           stream_options={"include_usage": True})
            args.cases.write_text("".join(json.dumps(
                {"payload": dict(payload, max_completion_tokens=n)}) + "\n" for n in (1, 63, 44)))

            def fake_send(port, data, timeout, on_first_text):
                now = time.perf_counter_ns()
                n = data.get("max_completion_tokens", 128)
                on_first_text()
                return now, dict(events=n, prompt_tokens=55 if n == 128 else 132227,
                                 cached_tokens=0 if n == 128 else 132159,
                                 completion_tokens=n, content_ns=list(range(1, n + 1)),
                                 text_sha256="f"*64), "private response"

            with (patch.object(run, "send", side_effect=fake_send),
                  patch.object(run, "idle"), patch.object(run, "ReadCounter") as reads,
                  patch.object(run, "restore", return_value=2.4) as restore,
                  patch.object(run, "faults", side_effect=[(1, 0), (9, 2), (22, 2)]*3),
                  redirect_stdout(io.StringIO())):
                reads.return_value.side_effect = [0, 71, 71, 81, 84, 84, 104, 107, 107, 107, 107, 109, 113]
                run.run(args)
            restore.assert_called_once_with(18082, args.slot, 132270)
            self.assertNotIn("private", args.out.read_text())
            rows = [json.loads(x) for x in args.out.read_text().splitlines()]
            self.assertEqual([(x["workload"], x["index"], x["epoch"]) for x in rows],
                             [("L", 1, 100), ("L", 2, 100), ("C", 1, 101)])
            self.assertEqual([x["slot_read_bytes"] for x in rows], [71, 71, 0])
            self.assertEqual([x["prefill_bytes"] for x in rows], [10, 20, 2])
            self.assertEqual([x["decode_bytes"] for x in rows], [3, 3, 4])
            self.assertEqual(args.faults.read_text().splitlines()[-1], "1,C,1,8,2,13,0")


if __name__ == "__main__":
    unittest.main()
