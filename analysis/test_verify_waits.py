"""Negative controls for the S4000 transfer and completion diagnostics."""
import re
import unittest

import verification as first
import verification_cost as cost
import verify_waits as study


class WaitEvidence(unittest.TestCase):
    def test_cpu_gpu_accounting(self):
        a=first.audit()
        b=study.audit()
        self.assertEqual(b["choice"],"plain")
        self.assertEqual(sum(r["transfer"]["checked"] for r in b["pilots"]["audit"]),1000366080)
        self.assertEqual(sum(r["transfer"]["polls"] for r in b["pilots"]["pump"]),10380)
        self.assertEqual(sum(r["transfer"]["hit"] for r in b["pilots"]["pump"]),220)
        for side in ("old","new"):
            for r in b["details"][side]:
                self.assertFalse(r["transfer"])
                self.assertEqual(r["counters"]["passes"]+r["accept"],127)
                self.assertEqual(bool(r["gate"]["lookups"]),side=="old")
        v=cost.compare_cost(a)
        self.assertEqual(v["matched"],79)
        self.assertEqual(v["means"]["join"]["shorter"],76)
        self.assertEqual(v["means"]["barriers"]["mean_difference"],-732)
        for report in (a,b):
            rows=cost.compare_cost(report)["cases"]
            for x in rows:
                self.assertAlmostEqual(x["unit_effect_ms"]+x["count_effect_ms"],x["stream_delta_ms"])
            self.assertEqual(sum(x["gap_to_31_ms"]<=0 for x in rows),report["at_31"])

    def test_corrupted_transfers(self):
        s=first.prior.sections((study.DATA/"audit77a/events.txt").read_text(encoding="utf8"))[0]
        dev=first.gate.records(s,"G76")[0]
        self.assertGreater(study.transfers(s,"audit",dev)["bytes"],0)
        for k in ("copies","bytes","checked","polls","hit","done"):
            with self.subTest(field=k):
                x=re.sub(r"(?m)^((?:M77|I77) [^\n]*?\b"+k+r"=)\d+",r"\g<1>0",s,count=1)
                self.assertNotEqual(s,x)
                with self.assertRaises(ValueError):
                    study.transfers(x,"audit",dev)
        with self.assertRaises(ValueError):
            study.transfers(s,"dma",dev)
        with self.assertRaises(ValueError):
            study.transfers(s,"pump",dev)

    def test_audit_chronology(self):
        p,d,g=[first.gate.load(study.DATA/(k+"77.json"))for k in ("frozen","selection","guard")]
        g["selection_time"]=int(g["windows"][8].split()[2])+1
        with self.assertRaises(ValueError):
            study.validate(study.DATA,p,d,g)
        d["selected"]="pump"
        with self.assertRaises(ValueError):
            study.choose(study.DATA,d)


if __name__=="__main__":
    unittest.main()
