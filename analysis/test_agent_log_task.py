import unittest
from pathlib import Path
from agent_log_task import audit, canonical, dispatch, task
from agent_tools import rows


class LogAction(unittest.TestCase):
    case = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/prefill/amx/tools86.jsonl"

    def test_context_and_natural_stop(self):
        path = self.case.parents[2]/"log128/host2048"
        result = audit(path)
        self.assertTrue(result["same_replies"] and result["same_requests"])
        for key in ("first", "repeat"):
            record = result[key]
            self.assertTrue(record["outcome"]["valid"])
            self.assertTrue(all(c["exact"] for c in record["calls"]))
            self.assertEqual([c["input"] for c in record["calls"]], [131103, 131176, 131174])
        self.assertAlmostEqual(result["first"]["outcome"]["first_branch_s"], 2556.886099, 6)
        self.assertAlmostEqual(result["repeat"]["outcome"]["wall_s"], 8.053224, 6)
        self.assertEqual([s["extra_positions"] for s in result["first"]["slots"]], [1, 1, 0])
        self.assertEqual(result["first"]["saved"], 131183)
        self.assertEqual(result["first"]["samples"]["oom_kills"], 0)
        data = rows(path/"longtool.jsonl")
        events = rows(path/"events.jsonl")
        with self.assertRaises(ValueError):
            dispatch(data, events)
        for change in (dict(finish="length"), dict(accepted=0), dict(completion_tokens=41)):
            with self.assertRaises(ValueError):
                dispatch([dict(data[0], **change)]+data[1:], events, final_draft_cap=2)

    def test_measured(self):
        data = rows(self.case)
        check = task(data, 1)
        self.assertTrue(all(c["exact"] for c in check["calls"]))
        self.assertLess(check["outcome"]["first_branch_s"], check["outcome"]["wall_s"])
        self.assertTrue(check["outcome"]["valid"])
        self.assertNotEqual(canonical(86, 120), canonical(86, 219))
        with self.assertRaises(ValueError):
            task(data)
        with self.assertRaises(ValueError):
            task(data[:-1], 1)

    def test_unknown_result(self):
        data = rows(self.case)
        data[1].update(valid=False, reply_sha256="7"*64)
        result = task(data[:2], 1)
        self.assertFalse(result["outcome"]["valid"])
        self.assertNotIn("wall_s", result["outcome"])
        self.assertFalse(result["calls"][-1]["exact"])
        for k, value in (("normalized_payload_sha256", "c"*64), ("accepted", 10000),
                         ("predicted_ms", 0), ("completion_tokens", 1)):
            data = rows(self.case)
            data[1][k] = value
            with self.assertRaises(ValueError):
                task(data, 1)
