"""Adversarial checks on graph alignment, numerical controls and matched settings."""
from copy import deepcopy
import re
import unittest

import verification as v


class VerifyEvidence(unittest.TestCase):
    def test_trial(self):
        report=v.audit()
        self.assertEqual(report["choice"],"host")
        self.assertEqual(sum(x["graphs"]["device"]["checked"] for x in report["pilots"]["audit"]),460985856)
        for arm in ("old","new"):
            summary=report["totals"][arm]
            self.assertEqual(summary["all"]["n"],summary["total"]["passes"])
            self.assertEqual(summary["total"]["passes"]+summary["total"]["accepted"],3*127)
            self.assertGreater(summary["graph_ns"],summary["routed_ns"])
            self.assertLess(summary["graph_ns"],sum(r["stream_ms"]for r in report["details"][arm])*1e6)
            self.assertEqual(summary["by_width"]["6"]["barriers"],3094 if arm=="old" else 2362)
            for item in report["details"][arm]:
                self.assertEqual(len(item["graphs"]["steps"]),item["counters"]["passes"])
                self.assertAlmostEqual(item["stream_ms"],item["code"]["median_itl_ms"]*127)
        self.assertEqual(report["totals"]["old"]["gpu_view"],0)
        self.assertGreater(report["totals"]["new"]["gpu_view"],0)
        self.assertEqual(report["at_31"],0)
        self.assertFalse(report["passed"])

    def test_reject_wrong_width_or_ownership(self):
        text=v.prior.sections((v.DATA/"w1xnew/events.txt").read_text(encoding="utf8"))[0]
        self.assertEqual(v.graph_audit(text,"host")["prelude"],2)
        for name in ("w","graph","groups","cuts","pack","batches","wait","layers"):
            with self.subTest(field=name):
                altered=re.sub(r"(?m)^(P76 w=[3-6] [^\n]*?\b"+name+r"=)\d+",
                               r"\g<1>"+("0" if name in ("graph","batches") else "99999999999"),
                               text,count=1) if name!="w" else text.replace("P76 w=6 ","P76 w=2 ",1)
                self.assertNotEqual(text,altered)
                with self.assertRaises(ValueError):
                    v.graph_audit(altered,"host")
        with self.assertRaises(ValueError):
            v.graph_audit(text.replace("G76 launches","ignored launches",1),"host")

    def test_select_and_clock_order(self):
        f,d,g=[v.gate.load(v.DATA/(k+"76.json"))for k in ("frozen","selection","guard")]
        q=deepcopy(g)
        q["transfer_time"]=q["selection_time"]-1
        with self.assertRaises(ValueError):
            v.validate(v.DATA,f,d,q)
        q=deepcopy(f)
        q["parts"]["host"]["tensor/libs4tensor.so"]="different"
        with self.assertRaises(ValueError):
            v.validate(v.DATA,q,d,g)
        d["selected"]="pair"
        with self.assertRaises(ValueError):
            v.choose(v.DATA,d)


if __name__=="__main__":
    unittest.main()
