"""Local tests only. No trace, endpoint or GPU is required."""
import json
from pathlib import Path
import tempfile
import unittest

import append_inputs
import first_trials as run
import transfer_cases


class Probes(unittest.TestCase):
    def test_new_cases(self):
        self.assertEqual(run.workloads(["n01"], None, None)["n01"],
                         [transfer_cases.payload("n01")])
        with self.assertRaises(ValueError):
            run.workloads(["n07"], None, None)
        with self.assertRaises(ValueError):
            run.workloads(["A256"], None, None)

    def test_request_counts(self):
        valid = dict(cached_tokens=132159, prompt_tokens=132415,
                     completion_tokens=48, events=48, content_ns=list(range(48)))
        run.validate("A256", valid, {}, True)
        for key in ("cached_tokens", "prompt_tokens", "completion_tokens", "events"):
            with self.assertRaises(ValueError):
                run.validate("A256", dict(valid, **{key: 0}), {}, True)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "slot"
            snap.touch()
            source = root / "batch.json"
            payload = [{"max_completion_tokens": 48, "stream": True}]
            data = dict.fromkeys(append_inputs.KEYS, payload)
            source.write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(run.workloads(["A256"], None, snap, source), {"A256": payload})
            del data["A128"]
            source.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                run.workloads(["A256"], None, snap, source)


if __name__ == "__main__":
    unittest.main()
