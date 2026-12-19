"""Contract checks for causal decisions, verified progress and matched timing."""
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest

from spec_policy import DATA, account, audit, period, sections
from fifth_position import guard, review


class PolicyEvidence(unittest.TestCase):
    def test_bounded_price_screen(self):
        for p in range(0,1001,25):
            for q in range(0,p+1,25):
                for extra in (40,100,160):
                    if guard(p,q,extra,"lower"):
                        self.assertTrue(guard(p,q,extra,"upper"))
        self.assertFalse(guard(1000,500,100,"upper"))
        self.assertTrue(guard(1000,499,100,"lower"))
        with self.assertRaises(ValueError):
            guard(250,251,100,"upper")
        probes=review()
        self.assertEqual(probes["k03"]["upper"]["lost_full"],2)
        timed=[r for k,r in probes.items() if k.startswith("j")]
        self.assertEqual(sum(r["upper"]["flagged"] for r in timed),6)
        self.assertEqual(sum(r["upper"]["lost_full"] for r in timed),0)

    def test_bounded_decisions(self):
        study=audit()
        self.assertEqual(study["fixtures"],dict(streams=150,checked=2511))
        self.assertEqual(len(study["details"]["new"]),3)
        for role in ("old","new"):
            for r in study["details"][role]:
                s=r["counters"]
                self.assertEqual(s["passes"]+s["accepted"],127)
                self.assertEqual(sum(x["delivered"] for x in s["trace"]),127)
                before_last=sum(x["wall_us"]for x in s["trace"])
                self.assertAlmostEqual(127e6/before_last,r["code"]["median_decode_tokens_s"])
                self.assertLessEqual(s["fast_target"],s["target"])
                self.assertEqual(s["checked"],0)
                self.assertEqual(r["output"],128)
        self.assertEqual(sum(x["counters"]["checked"]for x in study["calibration"]["verify"]),254)

    def test_reject_bad_shape_and_history(self):
        tag="j1xnew"
        t=sections((DATA/tag/"events.txt").read_text())[0]
        q=period(DATA/tag/"exposure.jsonl")[0]
        selection=json.loads((DATA/"selection73.json").read_text())["selected"]
        for k,v in (("kept",8),("room",9),("built",0),("step",0),("p5",1100),("tf",99)):
            changed=re.sub(r"(D73 .*\b)"+k+r"=\d+",r"\g<1>"+k+"="+str(v),t,count=1) if k!="step" else t.replace("D73 step=1 ","D73 step=0 ",1)
            with self.subTest(field=k),self.assertRaises(ValueError):
                account(changed,q,selection)
        with self.assertRaises(ValueError):
            sections("S19 dispatch class=0 position_limit=2\nD73 step=1 mode=1")

    def test_never_report_unequal_output_as_speedup(self):
        with tempfile.TemporaryDirectory() as d:
            tree=Path(d)/"records"
            shutil.copytree(DATA,tree)
            path=tree/"j1xnew/exposure.jsonl"
            records=period(path)
            records[0]["text_sha256"]="0"*64
            path.write_text("".join(json.dumps(r)+"\n"for r in records))
            outcome=audit(tree)
            self.assertFalse(outcome["passed"])
            comp=outcome["comparisons"]["old_to_new"]["code"]
            self.assertFalse(comp["comparable"])
            self.assertNotIn("rate_change_pct",comp)
            records[0]["cached_tokens"]=1
            path.write_text("".join(json.dumps(r)+"\n"for r in records))
            with self.assertRaises(ValueError):
                audit(tree)

    def test_long_return_guard(self):
        with tempfile.TemporaryDirectory() as d:
            tree=Path(d)/"records"
            shutil.copytree(DATA,tree)
            for i in (1,2,3):
                f=tree/f"j{i}xnew/exposure.jsonl"
                records=period(f)
                records[-1]["through_body_ns"]+=5000000000
                f.write_text("".join(json.dumps(r)+"\n"for r in records))
            outcome=audit(tree)
            self.assertFalse(outcome["comparisons"]["old_to_new"]["long_guard"])
            self.assertFalse(outcome["passed"])


if __name__=="__main__":
    unittest.main()
