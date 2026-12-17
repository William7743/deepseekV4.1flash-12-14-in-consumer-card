import copy
import io
import json
import unittest
from unittest.mock import patch
import agentx_tools as run
import agentx_loop as loop


class ToolStream(unittest.TestCase):
    def setUp(self):
        self.payload, self.wanted = run.fixture(86, 219)
        self.usage = dict(prompt_tokens=1680, completion_tokens=29,
                          prompt_tokens_details=dict(cached_tokens=1600))
        self.events = [
            dict(choices=[dict(delta=dict(role="assistant"))]),
            dict(choices=[dict(delta=dict(tool_calls=[dict(index=0, id="c1", type="function",
                 function=dict(name="lookup_run", arguments='{"run_'))]))]),
            dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,
                 function=dict(arguments='id":"%s"}' % self.wanted))]))]),
            dict(choices=[dict(delta={}, finish_reason="tool_calls")]),
            dict(choices=[], usage=self.usage, timings=dict(prompt_ms=2.7, predicted_ms=44.4))]

    def stream(self, events, done=True):
        body = b"".join(b"data: "+json.dumps(e).encode()+b"\n\n" for e in events)
        stream = io.BytesIO(body+(b"data: [DONE]\n\nrest" if done else b""))
        result = run.packet_stream(stream, 0, iter(range(1, 50)).__next__)
        self.assertEqual(stream.read(), b"")
        return result

    def test_fragmented(self):
        msg, row = self.stream(self.events)
        self.assertTrue(run.valid_call(msg, row["finish"], self.wanted))
        self.assertEqual(row["content_ns"], [2, 3])
        self.assertEqual((row["done_ns"], row["total_ns"]), (6, 7))
        self.assertEqual(row["cached_tokens"], 1600)
        self.assertEqual(row["predicted_ms"], 44.4)
        a, expected_a = run.followup(self.payload, msg, self.wanted, 1)
        b, expected_b = run.followup(self.payload, msg, self.wanted, 2)
        self.assertNotEqual(expected_a, expected_b)
        self.assertEqual(a["messages"][:-1], b["messages"][:-1])
        changed = copy.deepcopy(a)
        changed["messages"][-1]["tool_call_id"] = "c2"
        changed["messages"][-2]["tool_calls"][0]["id"] = "c2"
        self.assertEqual(run.normalized(a), run.normalized(changed))
        self.assertEqual(a["messages"][-1]["tool_call_id"], "c1")
        self.assertNotEqual(run.normalized(a), run.normalized(b))

    def test_reject_unknown_duplicate_and_multiple_calls(self):
        msg, _ = self.stream(self.events)
        self.assertFalse(run.valid_call(msg, "stop", self.wanted))
        self.assertFalse(run.valid_call(msg, "tool_calls", "R0000000"))
        call = msg["tool_calls"][0]
        call["function"]["name"] = "another_tool"
        self.assertFalse(run.valid_call(msg, "tool_calls", self.wanted))
        call["function"]["name"] = "lookup_run"
        for arg in ("{}", "invalid", '{"run_id":1,"run_id":"%s"}' % self.wanted,
                    '{"run_id":"%s","x":0}' % self.wanted):
            call["function"]["arguments"] = arg
            self.assertFalse(run.valid_call(msg, "tool_calls", self.wanted))
        msg, _ = self.stream(self.events)
        msg["tool_calls"] *= 2
        self.assertFalse(run.valid_call(msg, "tool_calls", self.wanted))

    def test_drains_text_and_rejects_partial(self):
        msg, row = self.stream([dict(choices=[dict(delta=dict(content="result"),
                                                   finish_reason="stop")]), self.events[-1]])
        self.assertEqual(msg, dict(role="assistant", content="result"))
        self.assertEqual(row["finish"], "stop")
        for events in (self.events[:-1], self.events[3:], [dict(error={})],
                       self.events[:3]+self.events[4:]):
            with self.assertRaises(ValueError):
                self.stream(events)
        with self.assertRaises(ValueError):
            self.stream(self.events, False)

    def test_stable_input(self):
        self.assertEqual(run.digest(self.payload),
                         "e0a2c479a75105ba3fd6439a4fa7fea909bacfb5e4269c216de1d2f90c6298fb")
        with patch.object(run, "count", side_effect=[1680, 1972, 2070]):
            req, wanted, rows, n = run.size(18081, 86, 219, 2048)
        self.assertEqual(n, 2070)
        self.assertGreater(rows, 86)
        self.assertEqual((req, wanted), run.fixture(rows, 219))

    def test_feedback_keeps_task(self):
        raw, steps, expected = loop.fixture(219, 32)
        for mode in ("structured", "progress"):
            req, updated, receipt = loop.fixture(219, 32, mode)
            self.assertEqual(req, raw)
            self.assertEqual(receipt, expected)
            for i, (old, new) in enumerate(zip(steps, updated)):
                self.assertEqual(old[:2], new[:2])
                obj = json.loads(new[2])
                self.assertEqual(obj["tool"], old[0])
                self.assertEqual(obj["status"], "success")
                self.assertEqual("next" in obj, mode == "progress")
                if not i:
                    self.assertEqual(obj["content"], old[2])
                    self.assertNotIn(steps[1][1]["new"], new[2])
                if i < 2:
                    self.assertNotIn(expected, new[2])
                else:
                    self.assertEqual(obj["receipt"], expected)
        with self.assertRaises(ValueError):
            loop.fixture(219, 32, "silent")

    def test_no_argument_hint_in_policy(self):
        payload, steps, receipt = loop.fixture(219, 32)
        original = copy.deepcopy(payload)
        for mode in ("scoped", "named"):
            self.assertEqual(loop.choose(payload, 0, mode), payload)
            self.assertEqual(loop.choose(payload, 3, mode)["tool_choice"], "none")
            for stage in (1, 2):
                req = loop.choose(payload, stage, mode)
                self.assertEqual(req["messages"], payload["messages"])
                self.assertNotIn(receipt, json.dumps(req))
                if mode == "scoped":
                    self.assertEqual(req["tools"], [loop.TOOLS[stage]])
                    self.assertEqual(req["tool_choice"], "auto")
                else:
                    self.assertEqual(req["tools"], payload["tools"])
                    self.assertEqual(req["tool_choice"],
                                     dict(type="function", function=dict(name=steps[stage][0])))
        self.assertEqual(payload, original)
        with self.assertRaises(ValueError):
            loop.choose(payload, 4, "scoped")

    def test_three_calls(self):
        payload, steps, receipt = loop.fixture(219, 32)
        self.assertNotIn(receipt, json.dumps(payload))
        for i, (name, args, _) in enumerate(steps):
            msg = dict(role="assistant", content="", tool_calls=[
                dict(id=f"tool-{i}", type="function", function=dict(
                    name=name, arguments=json.dumps(dict(reversed(list(args.items()))))))])
            self.assertFalse(loop.advance(payload, steps[i], msg, "length"))
            self.assertTrue(loop.advance(payload, steps[i], msg, "tool_calls"))
            self.assertFalse(loop.advance(payload, steps[i], msg, "tool_calls"))
        self.assertIn(receipt, payload["messages"][-1]["content"])
        results = [m for m in run.normalized(payload)["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in results], [f"fixture-{i}" for i in range(3)])

    def test_stable_tools_and_json_controller(self):
        payload, steps, receipt = loop.fixture(219, 32)
        initial = copy.deepcopy(payload)
        for i in range(4):
            guide = loop.choose(payload, i, "guide")
            focus = loop.choose(payload, i, "focus")
            self.assertEqual(guide["tools"], initial["tools"])
            if i in (1, 2):
                self.assertEqual(len(focus["tools"]), 1)
                self.assertEqual(focus["tools"][0]["function"]["name"], steps[i][0])
            self.assertNotIn(receipt, json.dumps([guide, focus]))
            if i:
                for req in [guide, focus]:
                    self.assertEqual(req["messages"][:-1], initial["messages"])
                    self.assertNotIn("queue-worker", req["messages"][-1]["content"])
                    self.assertNotIn("conf/workers.toml", req["messages"][-1]["content"])
        self.assertEqual(payload, initial)
        for i, step in enumerate(steps):
            req = loop.choose(payload, i, "json")
            self.assertNotIn("tools", req)
            self.assertNotIn(receipt, json.dumps(req))
            self.assertEqual(req["response_format"]["json_schema"]["schema"],
                             loop.TOOLS[i]["function"]["parameters"])
            correct = dict(role="assistant", content=json.dumps(step[1]))
            for bad in ("", "{}", '[["package","queue-worker"]]',
                        '{"package":"queue-worker","package":"queue-worker"}',
                        '{"package":"conf"}'):
                self.assertFalse(loop.advance_json(payload, req, step, dict(content=bad), "stop"))
            self.assertFalse(loop.advance_json(payload, req, step, correct, "length"))
            self.assertTrue(loop.advance_json(payload, req, step, correct, "stop"))
            self.assertEqual(payload["messages"][:-2], req["messages"])
        req = loop.choose(payload, 3, "json")
        self.assertNotIn("response_format", req)
        self.assertIn(receipt, req["messages"][-2]["content"])


if __name__ == "__main__":
    unittest.main()
