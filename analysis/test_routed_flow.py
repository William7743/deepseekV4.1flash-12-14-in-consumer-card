import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import routed_flow as flow
from routed_wide import compare_wide


def receipt(tag, group, phase, trial, index, w):
    if w == "L":
        prompt, cached, count = 132227, 132223, 63 if index == 1 else 44
    elif w.startswith("A"):
        prompt, cached, count = 132159 + int(w[1:]), 132159, 48
    else:
        prompt, cached, count = 55, 0, 128
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    times = [100000000 + i * 30000000 for i in range(count)]
    return dict(payload_sha256=digest(w + str(index)), text_sha256=digest(w),
                prompt_tokens=prompt, cached_tokens=cached, completion_tokens=count,
                events=count, headers_ns=1000000, content_ns=times, done_ns=times[-1]+1,
                total_ns=times[-1]+2, issue_offset_ns=5, through_body_ns=times[-1]+10,
                draft_tokens=104 if count == 128 else 0, accepted=101 if count == 128 else 0,
                trial=trial, index=index, epoch={"learn": 1, "exposure": 10, "append": 35}[phase]+trial,
                workload=w, mode=tag, read_bytes=0, prefill_bytes=0, decode_bytes=0,
                restore_ms=1 if w == "L" or w.startswith("A") else 0)


def fixture(root):
    for group in range(1, 5):
        for arm in ("base", "new"):
            tag = f"v{group}x{arm}"
            directory = root / tag
            directory.mkdir()
            for phase, seq in (("learn", ["L"] * 3), ("exposure", [f"v{group:02}", "L"]),
                               ("append", ["A256", "A1536"] if group == 4 else [])):
                if not seq:
                    continue
                rows = [receipt(tag, group, phase, i, j, w) for i, w in enumerate(seq)
                        for j in ([1, 2] if w == "L" else [1])]
                (directory / f"{phase}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def mutate(root, tag, phase, fn):
    path = root / tag / f"{phase}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    fn(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)

    def test_complete(self):
        report = flow.audit(self.root)
        self.assertTrue(report["comparable"])
        self.assertEqual(report["matched"], {"learn": 24, "exposure": 12, "append": 2})
        self.assertEqual(len(report["cases"]), 4)
        self.assertEqual(len(report["returns"]), 4)
        self.assertEqual(report["groups"]["warmup"]["base"]["requests"], 24)
        self.assertEqual(report["groups"]["long"]["new"]["requests"], 8)
        self.assertEqual(report["groups"]["long_pair_return"]["new"]["requests"], 4)
        self.assertEqual(report["cases"][0]["base_budget"]["cycles"], 26)
        self.assertFalse(report["passes_rollout_gate"])

    def test_return_regression_blocks_rollout(self):
        def shorten(rows):
            code = rows[0]
            code["content_ns"] = [n // 2 for n in code["content_ns"]]

        for group in range(1, 5):
            mutate(self.root, f"v{group}xnew", "exposure", shorten)
        result = flow.audit(self.root)
        self.assertTrue(result["passes_rollout_gate"])
        self.assertEqual(result["groups"]["code"]["new_wins"]["rate"], 4)
        self.assertEqual(result["groups"]["code"]["new_wins"]["itl"], 4)
        self.assertFalse(flow.audit(self.root, True)["passes_rollout_gate"])
        for group in range(1, 5):
            mutate(self.root, f"v{group}xnew", "exposure",
                   lambda rows: rows[-1].update(through_body_ns=9_000_000_000))
        self.assertFalse(flow.audit(self.root)["passes_rollout_gate"])

    def test_exploratory_hash_mismatch_disables_ratio(self):
        wide = self.root / "v1xwide"
        wide.mkdir()
        for phase in ("learn", "exposure"):
            path = self.root / "v1xbase" / f"{phase}.jsonl"
            (wide / path.name).write_text(path.read_text(encoding="utf8").replace(
                "v1xbase", "v1xwide"), encoding="utf8")
        mutate(self.root, "v1xwide", "exposure",
               lambda rows: rows[0].update(accepted=105, draft_tokens=108))
        self.assertTrue(compare_wide(self.root, 1)["matched_at_31"])
        mutate(self.root, "v1xwide", "exposure",
               lambda rows: rows[0].update(text_sha256="e" * 64))
        bad = compare_wide(self.root, 1)
        self.assertIsNone(bad["ratio_to_control"])
        self.assertFalse(bad["matched_at_31"])

    def test_drafts_only_opt_in(self):
        mutate(self.root, "v1xnew", "exposure", lambda rows: rows[0].update(accepted=100))
        self.assertFalse(flow.audit(self.root)["comparable"])
        self.assertTrue(flow.audit(self.root, True)["comparable"])
        mutate(self.root, "v1xnew", "exposure", lambda rows: rows[1].update(draft_tokens=1))
        self.assertFalse(flow.audit(self.root, True)["comparable"])

    def test_payload_mismatch_no_speed(self):
        mutate(self.root, "v2xnew", "exposure",
               lambda rows: rows[0].update(payload_sha256="a" * 64))
        result = flow.audit(self.root, True)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["groups"], {})
        self.assertEqual(result["diagnostics"][0]["differences"], ["payload_sha256"])

    def test_missing_and_bad_events(self):
        mutate(self.root, "v1xnew", "learn", lambda rows: rows.pop())
        with self.assertRaises(ValueError):
            flow.audit(self.root)
        rows = [receipt("v1xbase", 1, "exposure", 0, 1, "v01")]
        rows[0]["content_ns"][1] = rows[0]["content_ns"][0]
        with self.assertRaises(ValueError):
            flow.validate(rows, "v1xbase", "exposure", 1)


if __name__ == "__main__":
    unittest.main()
