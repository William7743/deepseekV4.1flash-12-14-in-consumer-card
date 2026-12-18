"""Require complete and matching schedules, even for slow or rejected rows."""
import copy
import json
import unittest
from lookahead_report import (DATA, check_schedule, digest, layout, paired, read_jsonl,
                              summarize, transfer_cases, trial)
from test_schedule_pairs import receipt


def code(key="n01", trial=0):
    return receipt(key, trial, mode="model", epoch=trial+10, accepted=1,
                   headers_ns=75, issue_offset_ns=10, through_body_ns=520,
                   payload_sha256=digest(transfer_cases.payload(key)))


def check(row):
    check_schedule([row], "n01", "model", "exposure")


class LockedTest(unittest.TestCase):
    def test_answers(self):
        x = code()
        check(x)
        paired([x], [x])
        for k in ("text_sha256", "draft_tokens", "accepted", "payload_sha256"):
            y = dict(x, **{k: 3 if k == "draft_tokens" else 0 if k == "accepted" else "a"*64})
            with self.assertRaises(ValueError):
                paired([x], [y])

    def test_question_reuse_and_clock(self):
        for key, v in {"cached_tokens": 1, "mode": "other", "epoch": 1,
                       "headers_ns": 101, "through_body_ns": 501,
                       "payload_sha256": "c"*64, "accepted": 2}.items():
            with self.assertRaises(ValueError):
                check(dict(code(), **{key: v}))

    def test_suffix(self):
        a = dict(code("n03"), epoch=35, workload="A256", cached_tokens=132159,
                 prompt_tokens=132415, completion_tokens=48, events=48,
                 content_ns=list(range(100, 148)), restore_ms=0.01)
        check_schedule([a], "A256", "model", "append")
        for field in ("cached_tokens", "prompt_tokens", "restore_ms"):
            with self.assertRaises(ValueError):
                check_schedule([dict(a, **{field: 0})], "A256", "model", "append")

    def test_dropped_pair(self):
        with self.assertRaises(ValueError):
            check_schedule([code()], "n01,n02", "model", "exposure")
        with self.assertRaises(ValueError):
            paired([code(), code("n02", 1)], [code()])

    def test_rate_wins(self):
        a = code()
        b = copy.deepcopy(a)
        b["content_ns"][-1] -= 5
        s = summarize([(a, b)])
        self.assertEqual(s["wins"]["tokens_s"], 1)
        self.assertEqual(s["wins"]["total_s"], 0)

    def test_lock(self):
        self.assertEqual(len(layout(DATA)), 4)

    def test_archived_pairs(self):
        report = trial()
        self.assertEqual(report["matched"], {"learn": 12, "exposure": 18, "append": 4})
        self.assertEqual(report["first_code_in_process"]["trial"]["requests"], 2)
        self.assertEqual(report["code"]["trial"]["rate_ge_31"], 0)

    def test_deployed_build(self):
        meta = json.loads((DATA/"lock27.json").read_text())
        checks = json.loads((DATA/"live27/checks.json").read_text())
        libs = meta["profiles"]["combined27"]
        self.assertEqual(checks["validated_libs"], {k: v for k, v in libs.items()
                                                    if not k.endswith(".sh")})
        self.assertTrue(checks["snapshot_bytes_compared"])
        self.assertEqual(checks["restored_tokens"], 132270)
        self.assertEqual(checks["restored_bytes"], 457320868)
        for phase, n in (("learn", 6), ("exposure", 3)):
            a = list(read_jsonl(DATA / "merged27a" / (phase+".jsonl")))[:n]
            b = list(read_jsonl(DATA / "live27" / (phase+".jsonl")))
            self.assertEqual(len(paired(a, b)["rows"]), n)


if __name__ == "__main__":
    unittest.main()
