from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import agentx_loop as loop


def call(step, index):
    return dict(role="assistant", content="", tool_calls=[dict(
        id="n"+str(index), type="function", function=dict(
            name=step[0], arguments=json.dumps(step[1], separators=(",", ":"))))])


class Projects(unittest.TestCase):
    def test_file_actions(self):
        for policy in ("guide", "retain", "brief", "json", "recall"):
            for project in loop.PROJECTS:
                with self.subTest(policy=policy, project=project), tempfile.TemporaryDirectory() as d:
                    payload, steps, receipt = loop.fixture(253, 16, project=project)
                    file = loop.ConfigFile(Path(d), project, steps)
                    self.assertEqual(file.file.read_bytes(), steps[0][2].encode("utf-8"))
                    for i, step in enumerate(steps):
                        req = loop.choose(payload, i, policy)
                        original = deepcopy(req)
                        self.assertNotIn(receipt, json.dumps(req))
                        previous = deepcopy(payload)
                        self.assertFalse(loop.commit_tool(payload, req, policy, step,
                                         call(step, i), "length", file))
                        self.assertEqual(file.stage, i)
                        self.assertEqual(payload, previous)
                        if policy == "recall" and i == 2:
                            self.assertIn(payload["messages"][1]["content"], req["messages"][-1]["content"])
                        if policy in ("json", "recall"):
                            msg, finish = dict(role="assistant", content=json.dumps(step[1])), "stop"
                        else:
                            msg, finish = call(step, i), "tool_calls"
                        self.assertTrue(loop.commit_tool(payload, req, policy, step, msg, finish, file))
                        if policy != "guide":
                            self.assertEqual(payload["messages"][:-2], original["messages"])
                        self.assertEqual(file.stage, i+1)
                    self.assertIn(receipt, json.dumps(payload))
                    self.assertEqual(receipt, "PASS-"+file.file_sha256[:9])
                    self.assertEqual(file.file.read_text(), steps[0][2].replace(
                        steps[1][1]["old"], steps[1][1]["new"]))

    def test_bounds_and_changed_file(self):
        with self.assertRaises(ValueError):
            loop.fixture(253, 16, project="../workers")
        with tempfile.TemporaryDirectory() as d:
            payload, steps, receipt = loop.fixture(2, 10)
            file = loop.ConfigFile(Path(d), "workers", steps)
            for name, args in [("read_config", dict(path="../test")), ("run_checks", steps[2][1]),
                               ("other", steps[0][1])]:
                with self.assertRaises(ValueError):
                    file(name, args)
            file(*steps[0][:2])
            for change in [dict(old="wrong"), dict(new="max_attempts = 7\nextra = 1"),
                           dict(new="max_attempts = 995"), dict(path="/tmp/bad")]:
                with self.assertRaises(ValueError):
                    file("replace_line", dict(steps[1][1], **change))
            file(*steps[1][:2])
            file.file.write_text(file.file.read_text()+"\nextra = 1")
            with self.assertRaises(ValueError):
                file(*steps[2][:2])
            self.assertIsNone(file.file_sha256)
