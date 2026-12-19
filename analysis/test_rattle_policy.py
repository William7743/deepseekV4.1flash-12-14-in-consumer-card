"""Mutation checks for the Rattle table, matched timing and the real gate records."""
import re
import unittest

from rattle_policy import (DATA, TABLE, audit, check_table, gate_audit, header, prior)


class RattleEvidence(unittest.TestCase):
    def test_binary(self):
        raw=(DATA/"compiler/threshold.bin").read_bytes()
        self.assertEqual(check_table(raw),TABLE)
        self.assertIn(TABLE.encode(),header(raw))
        for bad in (raw[:-1],raw+b"x",b"\x01"+raw[1:],raw[:-1]+b"\x9f"):
            with self.assertRaises(ValueError):
                check_table(bad)

    def test_mutated_decisions(self):
        for tag,rule in (("z1xnew",1),("verify74a",2)):
            text=prior.sections((DATA/tag/"events.txt").read_text(encoding="utf8"))[0]
            self.assertGreater(gate_audit(text,rule)["clipped"],0)
            for pattern in ("cut5","price4","prior","rule","issue","step"):
                with self.subTest(field=pattern):
                    fake = re.sub(r"(D74 [^\n]*?\b"+pattern+r"=)\d+",r"\g<1>9999",text,count=1)
                    self.assertNotEqual(fake,text)
                    with self.assertRaises(ValueError):
                        gate_audit(fake,rule)
            with self.assertRaises(ValueError):
                gate_audit(text,0)

    def test_verified_progress(self):
        study = audit()
        self.assertEqual(study["choice"],"gate")
        self.assertEqual(study["fixtures"]["streams"],120)
        self.assertEqual(study["fixtures"]["clipped"],0)
        self.assertGreater(study["gate"]["removed"],0)
        for arm in ("old","new"):
            for r in study["details"][arm]:
                self.assertEqual(r["counters"]["passes"]+r["accept"],127)
                self.assertAlmostEqual(1000/r["code"]["median_itl_ms"],r["code"]["median_decode_tokens_s"])
                self.assertEqual(r["counters"]["checked"],0)
        self.assertEqual(study["at_31"],sum(r["code"]["median_decode_tokens_s"]>=31
                                             for r in study["details"]["new"]))


if __name__ == "__main__":
    unittest.main()
