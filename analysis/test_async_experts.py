import json
from pathlib import Path
import tempfile
import unittest

from async_experts import check_group
from test_routed_flow import receipt


class AsyncTrial(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.plan = {"mode": "width", "warmup_pairs": 2}
        for arm in ("base", "new"):
            tag = "i1x" + arm
            folder = self.dir / tag
            folder.mkdir()
            for phase, order in (("learn", ["L", "L"]), ("exposure", ["i01", "L"])):
                items = [receipt(tag, 1, phase, trial, j, w)
                         for trial, w in enumerate(order)
                         for j in ([1, 2] if w == "L" else [1])]
                if arm == "new" and phase == "exposure":
                    items[0].update(accepted=105, draft_tokens=108)
                (folder / (phase + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in items), encoding="utf8")

    def change(self, index, **kwargs):
        p = self.dir / "i1xnew" / "exposure.jsonl"
        items = list(map(json.loads, p.read_text(encoding="utf8").splitlines()))
        items[index].update(**kwargs)
        p.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf8")

    def test_only_code_may_change_draft_counts(self):
        result = check_group(self.dir, self.plan, 1)
        self.assertEqual([len(result[k]) for k in ("warm", "code", "long")], [4, 1, 2])
        self.assertFalse(result["differences"])
        self.change(1, draft_tokens=1)
        self.assertTrue(check_group(self.dir, self.plan, 1)["differences"])

    def test_payload_and_text_checked(self):
        self.change(0, payload_sha256="0" * 64, text_sha256="1" * 64)
        result = check_group(self.dir, self.plan, 1)
        self.assertEqual(result["code"], [])
        self.assertEqual(result["differences"][0][-1], ["payload_sha256", "text_sha256"])

    def test_mislabelled_cap_or_missing_warmup(self):
        with self.assertRaises(ValueError):
            check_group(self.dir, dict(self.plan, mode="strict"), 1)
        with self.assertRaises(ValueError):
            check_group(self.dir, dict(self.plan, warmup_pairs=3), 1)


if __name__ == "__main__":
    unittest.main()
