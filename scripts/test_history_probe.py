"""Validate diagnostic mode files and paired slot timing without a network request."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import branch_wait
from history_probe import plan, select


class HistoryProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.path = self.directory / "control"
        self.path.write_text("127 0 0\n")
        (self.directory / "choice").write_text("2\n")

    def test_masks(self):
        self.assertEqual(plan("base"), (2, 127))
        self.assertEqual(plan("tail"), (2, 383))
        self.assertEqual(plan("shadow"), (2, 511))
        self.assertEqual(plan("w4p67graph"), (4, 99967))
        self.assertEqual(plan("w4p67both"), (4, 231039))
        self.assertEqual(plan("w2p54base"), (2, 27775))
        with self.assertRaises(ValueError):
            plan("w9p54both")
        select(self.path, "w4p67graph", 3)
        self.assertEqual(self.path.read_text(), "99967 0 3\n")
        self.assertEqual((self.directory / "choice").read_text(), "4\n")
        with self.assertRaises(ValueError):
            select(self.path, "tail", 0)

    def test_reject_partial_controls(self):
        (self.directory / "choice").unlink()
        with self.assertRaises(ValueError):
            select(self.path, "tail", 3)
        self.assertEqual(self.path.read_text(), "127 0 0\n")

    def test_branch_schedule(self):
        (self.directory / "pid").write_text("1")
        out = self.directory / "pairs.jsonl"
        args = [
            "test",
            "--root",
            str(self.directory),
            "--cases",
            "unused.jsonl",
            "--slot",
            "unused.bin",
            "--out",
            str(out),
        ]

        def reply(port, body, timeout):
            return (
                branch_wait.time.perf_counter_ns(),
                dict(
                    prompt_tokens=132227,
                    cached_tokens=132223,
                    completion_tokens=body,
                    events=body,
                    content_ns=[1],
                    text_sha256="a" * 64,
                ),
                "private",
            )

        with (
            patch("sys.argv", args),
            patch.object(branch_wait, "load_cases", return_value=[63, 44]),
            patch.object(branch_wait, "idle"),
            patch.object(branch_wait, "send", side_effect=reply),
            patch.object(branch_wait, "restore", return_value=1.0) as restore,
            patch.object(branch_wait.bench, "ReadCounter", return_value=lambda: 0),
            patch.object(branch_wait.os, "umask"),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            branch_wait.run()
        rows = list(map(json.loads, out.read_text().splitlines()))
        self.assertEqual(len(rows), 24)
        self.assertEqual(restore.call_count, 6)
        self.assertEqual(sum(x["mode"] == "resident" for x in rows), 8)
        self.assertNotIn("private", out.read_text())


if __name__ == "__main__":
    unittest.main()
