from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import agent_prefixes as ap


def event(ids, model="x", kind="s"):
    return {"hash_ids": ids, "in": 64*len(ids), "out": 91, "type": kind, "model": model}


class PrefixStudy(unittest.TestCase):
    def test_boundaries(self):
        nested = dict(type="subagent", requests=[event([9], kind="n"), event([9, 4], kind="n")])
        trace = dict(hash_id_scope="local", block_size=64,
                     requests=[event([9]), nested, event([9]), event([9, 8], "other"),
                               event([9, 7], "other"), event([1], "other"),
                               event([]), event([1])])
        raw = json.dumps(trace).encode() + b"\n"
        with self.assertRaises(ValueError):
            ap.summarize_stream([raw])
        with patch.object(ap, "SHA256", hashlib.sha256(raw).hexdigest()):
            result = ap.summarize_stream([raw])
        counts = result["counts"]
        self.assertEqual([counts[k] for k in ("requests", "outer_pairs", "outer_shares_prefix",
                         "nested_pairs", "nested_extensions", "forks", "partial_or_empty")],
                         [9, 2, 1, 1, 1, 1, 1])
        h = result["histograms"]
        self.assertEqual(h["outer_rewind"]["p50"], 64)
        self.assertEqual(h["shared"]["le"]["0"], 1)
        self.assertEqual(h["nested_new"]["mean"], 64)
        for settings in (dict(block_size=128), dict(hash_id_scope="global"),
                         dict(requests=[dict(event([9]), out=-1)])):
            with self.assertRaises(ValueError):
                ap.inspect(dict(trace, **settings), defaultdict(Counter), Counter())

    def test_aggregates(self):
        path = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/extensions/prefixes.json"
        result = json.loads(path.read_text())
        self.assertEqual(result["sha256"], ap.SHA256)
        counts = result["counts"]
        h = result["histograms"]
        self.assertEqual(counts["requests"], h["input"]["n"])
        self.assertEqual(counts["eligible_pairs"], h["new"]["n"])
        self.assertEqual(counts["shares_prefix"], h["new_with_prefix"]["n"])
        self.assertEqual(counts["forks"], h["fork_rewind"]["n"])
        self.assertEqual(counts["128k_requests"], 52430)
        self.assertLessEqual(h["long_new"]["n"], counts["128k_requests"])
        self.assertEqual(h["long_output"]["n"], h["outer_long_new"]["n"] + h["nested_long_new"]["n"])
        for name in ("outer", "nested"):
            self.assertEqual(counts[name+"_shares_prefix"], h[name+"_new"]["n"])
            self.assertEqual(counts[name+"_extensions"], h[name+"_rewind"]["le"]["0"])
        self.assertEqual(h["outer_long_new"]["p50"], 1664)
        self.assertEqual(h["outer_long_output"]["p50"], 692)
        for row in h.values():
            cuts = [row[f"p{x}"] for x in [25, 50, 75, 90, 95, 99]]
            self.assertEqual(sorted(cuts), cuts)
            self.assertLessEqual(cuts[-1], row["maximum"])
            cumulative = [row["le"][str(k)] for k in ap.LIMITS]
            self.assertEqual(sorted(cumulative), cumulative)
            self.assertLessEqual(cumulative[-1], row["n"])

    def test_rank(self):
        self.assertEqual(ap.summarize(Counter()), {"n": 0})
        self.assertEqual(ap.summarize(Counter({3: 4, 1: 4}))["p50"], 1)
        self.assertEqual(ap.common([1, 2, 4], [1, 8, 4]), 1)
        self.assertEqual(ap.common([1, 2], [1, 2, 4]), 2)
