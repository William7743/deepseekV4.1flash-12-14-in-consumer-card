"""The first reply, output equivalence and return guard all matter."""
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest

from compute import DATA, audit, hardware_counters


class ComputeChecks(unittest.TestCase):
    def test_exact_proof(self):
        log=(DATA/"proof70a/events.txt").read_text()
        proof=hardware_counters(log,"fused",True)
        self.assertEqual(proof["resident_rows"],21760)
        self.assertEqual(proof["packed_bytes_checked"],21760*9*292)
        self.assertGreater(proof["chain_verified_min"],100000000)
        self.assertGreater(proof["shared_calls_verified_min"],20000000)

    def test_counter_corruption(self):
        log=(DATA/"k1xnew/events.txt").read_text()
        for key in ("fallback","audit","joined","refused"):
            bad=re.sub(r"\b"+key+r"=\d+",key+"=999999",log)
            with self.subTest(key=key), self.assertRaises(ValueError):
                hardware_counters(bad,"fused")

    def test_all_fresh_streams(self):
        report=audit()
        self.assertEqual(report["selected"],"fused")
        rows=[x for x in report["measurements"] if x["tag"].endswith("new")]
        self.assertEqual(len(rows),3)
        for r in rows:
            self.assertEqual(r["output"],128)
            self.assertEqual(r["cached"],0)
            self.assertAlmostEqual(r["code"]["median_itl_ms"]*r["code"]["median_decode_tokens_s"],1000)
            self.assertEqual(r["budget"]["cycles"],127-r["accept"])
            self.assertGreater(r["counters"]["resident_rows"],0)
        self.assertAlmostEqual(rows[0]["code"]["median_decode_tokens_s"],33.37,places=2)
        self.assertLess(rows[1]["code"]["median_decode_tokens_s"],31)
        self.assertFalse(report["passed"])

    def test_reject_stale_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgt=Path(tmp)/"data"
            shutil.copytree(DATA,tgt)
            path=tgt/"k1xnew/exposure.jsonl"
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            rows[0]["content_ns"][1]=rows[0]["content_ns"][0]
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            with self.assertRaises(ValueError):
                audit(tgt)

    def test_different_text_disables_speedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgt=Path(tmp)/"data"
            shutil.copytree(DATA,tgt)
            path=tgt/"k1xnew/exposure.jsonl"
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            rows[0]["text_sha256"]="0"*64
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            s=audit(tgt)["comparisons"]["control_to_new"]
            self.assertFalse(s["code"]["comparable"])
            self.assertNotIn("rate_change_pct",s["code"])
            self.assertFalse(s["passed"])

    def test_no_counting_repeated_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgt=Path(tmp)/"data"
            shutil.copytree(DATA,tgt)
            path=tgt/"k2xnew/exposure.jsonl"
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            rows[0]["cached_tokens"]=16
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            with self.assertRaises(ValueError):
                audit(tgt)


if __name__=="__main__":
    unittest.main()
