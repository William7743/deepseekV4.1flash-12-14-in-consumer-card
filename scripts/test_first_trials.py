"""Exercise the first-use runner with synthetic responses only."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import first_trials as run


class FirstTrialsTest(unittest.TestCase):
    def test_rattle_prompts(self):
        for mod in (run.fresh_rattle_cases, run.fresh_reserve_cases, run.fresh_verify_cases, run.fresh_wait_cases):
            data = run.workloads(list(mod.CASES), None, None)
            self.assertEqual(data, {k:[mod.payload(k)] for k in mod.CASES})
            for item in data.values():
                self.assertFalse(item[0]["cache_prompt"])
                self.assertEqual(item[0]["max_tokens"],128)

    def test_schedule_and_validation(self):
        for order in ([], [""], ["d00"], ["h13"], ["C", "bad"]):
            with self.assertRaises(ValueError):
                run.workloads(order, None, None)
        with patch.object(run.first_cases, "payload", return_value={"synthetic": True}) as payload:
            data = run.workloads(["d01", "h12", "d01"], None, None)
            self.assertEqual(set(data), {"d01", "h12"})
            self.assertEqual(payload.call_count, 2)
        row = dict(completion_tokens=2, events=2, content_ns=[1, 2], cached_tokens=0)
        run.validate("h12", row, {}, False)
        for bad in (
            dict(row, completion_tokens=1),
            dict(row, completion_tokens=129),
            dict(row, cached_tokens=1),
            dict(row, events=1),
            dict(row, content_ns=[1]),
        ):
            with self.assertRaises(ValueError):
                run.validate("d01", bad, {}, False)

    def test_trial_output_and_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                schedule="L,h01,C,d01",
                pid=1,
                port=18082,
                timeout=20,
                allow_ram_cache=False,
                faults=root / "faults.csv",
                quota=root / "quota.csv",
                private_windows=root / "windows",
                epoch=10,
                mode="automatic",
                cases=None,
                slot=root / "slot",
                out=root / "phase.jsonl",
            )
            payload = {"max_tokens": 128}
            data = {
                "L": [dict(payload, long=True)],
                "C": [payload],
                "h01": [dict(payload, case="held")],
                "d01": [payload],
            }

            def fake_send(port, body, timeout, on_first_text):
                start = time.perf_counter_ns()
                on_first_text()
                long = body.get("long", False)
                n = 128 if long or body is payload else 3
                return (
                    start,
                    dict(
                        events=n,
                        prompt_tokens=132227 if long else 55,
                        cached_tokens=132159 if long else 0,
                        completion_tokens=n,
                        content_ns=list(range(1, n + 1)),
                        text_sha256="f" * 64,
                    ),
                    "secret",
                )

            with (
                patch.object(run, "workloads", return_value=data),
                patch.object(run, "send", side_effect=fake_send) as send,
                patch.object(run, "idle"),
                patch.object(run, "ReadCounter", return_value=lambda: 10),
                patch.object(run, "restore", return_value=2.5) as restore,
                patch.object(run, "faults", return_value=(3, 1)),
                patch.object(
                    run,
                    "cgroup_stats",
                    side_effect=[(0, 0, 0, 0, 0), (9000000, 18000, 1, 0, 0)] * 4,
                ),
            ):
                run.run(args)
            sampled = [json.loads(line) for line in args.out.read_text().splitlines()]
            self.assertEqual([r["restore_ms"] for r in sampled], [2.5, 0, 0, 0])
            self.assertEqual([r["quota_window_ns"] for r in sampled], [9000000] * 4)
            self.assertIn("0,L,1,9.0,18.0,2.0,1,0,0.0", args.quota.read_text())
            restore.assert_called_once_with(18082, args.slot, 132270)
            self.assertEqual(send.call_count, 4)
            raw = args.out.read_text()
            self.assertNotIn("secret", raw)
            rows = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(
                [(r["workload"], r["trial"], r["epoch"]) for r in rows],
                [("L", 0, 10), ("h01", 1, 11), ("C", 2, 12), ("d01", 3, 13)],
            )
            self.assertEqual(rows[0]["restore_ms"], 2.5)
            self.assertEqual(rows[1]["restore_ms"], 0.0)
            windows = args.private_windows.read_text().splitlines()
            self.assertEqual(len(windows), 4)
            self.assertEqual(windows[1].split()[:4], ["phase", "1", "h01", "1"])
            self.assertEqual(len(args.faults.read_text().splitlines()), 5)

    def test_reject_invalid_response_before_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                schedule="d01",
                pid=1,
                port=18082,
                timeout=20,
                allow_ram_cache=False,
                faults=None,
                private_windows=None,
                epoch=1,
                mode="automatic",
                cases=None,
                slot=None,
                out=Path(tmp) / "results",
            )

            def fake_send(port, payload, timeout, on_first_text):
                on_first_text()
                return (
                    0,
                    dict(events=1, completion_tokens=1, content_ns=[1], cached_tokens=0),
                    "",
                )

            with (
                patch.object(run, "workloads", return_value={"d01": [{}]}),
                patch.object(run, "send", side_effect=fake_send),
                patch.object(run, "idle"),
                patch.object(run, "ReadCounter", return_value=lambda: 0),
            ):
                with self.assertRaises(ValueError):
                    run.run(args)
            self.assertEqual(args.out.read_text(), "")


if __name__ == "__main__":
    unittest.main()
