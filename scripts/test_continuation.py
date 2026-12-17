"""Loopback-free tests of the archived-continuation driver."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import continuation as c


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.control = self.root / "control"
        self.control.write_text("0 0 0\n", encoding="ascii")
        self.slot = self.root / "test.bin"
        self.slot.write_bytes(b"slot")
        self.cases = self.root / "case.jsonl"
        self.payload = dict(model=c.MODEL, seed=42, stream=True, temperature=0,
                            stream_options={"include_usage": True}, max_completion_tokens=3)
        self.cases.write_text((json.dumps(dict(payload=self.payload)) + "\n") * 3, encoding="utf8")

    def test_control_is_opt_in(self):
        c.select(None, "static", 0)
        with self.assertRaises(ValueError):
            c.select(None, "127", 1)
        c.select(self.control, "127", 1)
        self.assertEqual(self.control.read_text(), "127 0 1\n")
        for mode in ("-1", "1 1 1", "256", "262144"):
            with self.assertRaises(ValueError):
                c.select(self.control, mode, 1)
        with self.assertRaises(ValueError):
            c.select(self.slot, "0", 1)

    def test_preparation_call_is_skipped(self):
        self.assertEqual(c.load_cases("archived", self.cases), [self.payload] * 2)
        self.cases.write_text('{"payload": {}}\n' * 3)
        with self.assertRaises(ValueError):
            c.load_cases("archived", self.cases)

    def test_one_restore_for_two_requests_and_no_text_export(self):
        args = SimpleNamespace(workload="archived", port=18082, pid=1, timeout=300,
                               slot=self.slot, minimum=20, cases=self.cases, control_file=self.control,
                               schedule="0,127", out=self.root / "results.jsonl", prompt=25,
                               cached=20, record_mismatch=False)
        reply = dict(payload_sha256="a" * 64, text_sha256="b" * 64, prompt_tokens=25,
                     cached_tokens=20, completion_tokens=3, draft_tokens=2, accepted=2, events=3,
                     content_ns=[11, 20, 40], total_ns=54)
        status = dict(id_slot=0, n_restored=20, n_read=4, timings={"restore_ms": 1})
        with (patch.object(c.bench, "ReadCounter", return_value=lambda: 3),
              patch.object(c, "idle"), patch.object(c, "post", return_value=status) as restore,
              patch.object(c, "send", side_effect=lambda *a, **k: (1, reply.copy(), "private")) as send,
              patch.object(c.os, "umask"), patch("builtins.print")):
            c.run(args)
            self.assertEqual(restore.call_count, 2)
            self.assertEqual(send.call_count, 4)
            with self.assertRaises(FileExistsError):
                c.run(args)
        text = args.out.read_text()
        self.assertNotIn("private", text)
        records = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([(r["mode"], r["index"]) for r in records],
                         [("0", 1), ("0", 2), ("127", 1), ("127", 2)])


if __name__ == "__main__":
    unittest.main()
