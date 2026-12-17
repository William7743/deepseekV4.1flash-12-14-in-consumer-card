import copy
from pathlib import Path
import unittest
from agent_tools import check, compare, rows
from agent_tool_trace import reports, coverage
from agent_protocol import report, diagnose


class Functional(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/tools/verify-wide"

    def test_trace(self):
        stats = list(reports())
        self.assertEqual([n for _, n, _ in stats], [92335, 50378, 58841])
        self.assertEqual(stats[0][2]["matches"], [False, False])
        self.assertAlmostEqual(stats[2][2]["experts_s"], 44.579926903)
        with self.assertRaises(ValueError):
            coverage([])
        with self.assertRaises(ValueError):
            coverage([dict(graph=1, nodes=1, begin_ns=0, span_ns=2, gate_ns=0, up_ns=0,
                           down_ns=0, query_ns=0, a_ns=1, b_ns=1, attention_ns=1)])

    def test_measure(self):
        data = rows(self.root/"short.jsonl")
        a = check(data)
        self.assertAlmostEqual(a["wall_s"], 70.343797733)
        self.assertAlmostEqual(a["wall_s"], a["first_s"]+a["follow_s"])
        self.assertEqual(compare(data, data), (a, a))
        with self.assertRaises(ValueError):
            check(data, 131072)

    def test_record_failure(self):
        data = rows(self.root/"edit.jsonl")
        result = check(data)
        self.assertFalse(result["valid"])
        self.assertNotIn("wall_s", result)
        self.assertEqual(result["failed_index"], 1)
        self.assertEqual(data[0]["reply_sha256"], data[1]["reply_sha256"])
        with self.assertRaises(ValueError):
            check(data[:1])
        with self.assertRaises(ValueError):
            compare(data, data)

    def test_malformed(self):
        base = rows(self.root/"mid.jsonl")
        for key, value in (("offset_ns", 1), ("valid", False), ("index", 2),
                           ("done_ns", 1), ("headers_ns", -1), ("events", 0),
                           ("finish", "length"), ("read_bytes", -1),
                           ("reply_sha256", base[2]["reply_sha256"])):
            other = copy.deepcopy(base)
            other[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(other)

    def test_protocol(self):
        self.assertEqual(report(), {("auto", "second read", 569): 5,
                                    ("named", "second read", 569): 2,
                                    ("scoped", "directory used as package", 11): 2})
        data = rows(self.root.parent/"protocol/scoped_raw_32_219.jsonl")
        data[2]["reply_sha256"] = "c"*64
        self.assertEqual(diagnose(data), "other")
        for key in ("policy", "feedback"):
            wrong = copy.deepcopy(data)
            wrong[1][key] = "invalid"
            with self.assertRaises(ValueError):
                check(wrong)
        data = rows(self.root/"short.jsonl")
        changed = copy.deepcopy(data)
        for r in changed:
            r["seed"] += 1
        with self.assertRaises(ValueError):
            compare(data, changed)

    def test_json_turns(self):
        data = rows(self.root.parent/"protocol/scoped_raw_32_219.jsonl")
        for r in data:
            r.update(policy="json", finish="stop")
        self.assertEqual(check(data)["failed_index"], 2)
        data[1]["finish"] = "tool_calls"
        with self.assertRaises(ValueError):
            check(data)

    def test_pair(self):
        base = rows(self.root/"mid.jsonl")
        for key, value in (("cached_tokens", 0), ("reply_sha256", "c"*64),
                           ("normalized_payload_sha256", "b"*64), ("completion_tokens", 8)):
            other = copy.deepcopy(base)
            other[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(base, other)
        x = copy.deepcopy(base)
        x[1]["payload_sha256"] = "d"*64
        self.assertEqual(*compare(base, x))
