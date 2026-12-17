from copy import deepcopy
import unittest
from agent_edit import GUIDED, audit, compare_native, rows


class EditAudit(unittest.TestCase):
    def test_recorded(self):
        data = [rows(p) for p in GUIDED.glob("*.jsonl")]
        self.assertEqual(len(data), 6)
        reports = [audit(d) for d in data]
        self.assertEqual(sum(r["result"]["valid"] for r in reports), 5)
        failure, = (r for r in reports if not r["result"]["valid"])
        self.assertEqual(failure["reason"], "directory used as package")
        self.assertNotIn("wall_s", failure["result"])
        self.assertEqual(failure["result"]["failed_index"], 2)
        self.assertEqual(failure["generated"], 67)

    def test_native_pair(self):
        guide, focus = [rows(GUIDED/(s+"_raw_32_219.jsonl")) for s in ("guide", "focus")]
        a, b = compare_native(guide, focus)
        self.assertEqual((a["new"], b["new"]), (1230,2097))
        self.assertEqual((a["generated"], b["generated"]), (178,178))
        for key, value in (("project","fetch"), ("action_ns",10**14), ("accepted",-1),
                           ("reply_sha256","1"*64), ("normalized_payload_sha256","0"*64)):
            changed = deepcopy(guide)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(changed)
        with self.assertRaises(ValueError):
            compare_native(guide, rows(GUIDED/"json_structured_4_283.jsonl"))
        with self.assertRaises(ValueError):
            compare_native(guide, rows(GUIDED/"focus_structured_4_283.jsonl"))
