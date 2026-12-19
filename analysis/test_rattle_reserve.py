"""The host-memory study must account for reads, disposal, and complete replies."""
import re
import unittest
import rattle_reserve as study
import rattle_diagnostic as diagnostic


class ReserveEvidence(unittest.TestCase):
    def test_cache_control(self):
        result=study.audit()
        self.assertEqual(result["choice"],"warm")
        for label in ("old","new"):
            work=result["details"][label]
            self.assertEqual(len(work),3)
            for item in work:
                counters=item["counters"]
                self.assertEqual(counters["passes"]+counters["accepted"],127)
                self.assertEqual(item["cache"]["compared"],0)
                self.assertGreater(item["final_text_to_body_ms"],0)
                self.assertAlmostEqual(item["stream_ms"]/127,item["code"]["median_itl_ms"])
        self.assertEqual(result["totals"]["new"]["reread"],0)
        self.assertGreater(result["totals"]["old"]["reread"],0)
        for label in ("old","large","warm"):
            self.assertEqual(result["pilots"][label][0]["cache"]["compared"],24)
        old_vs_new=result["comparisons"]["old_to_new"]
        if result["passed"]:
            self.assertTrue(old_vs_new["long_guard"])
            self.assertFalse(old_vs_new["differences"])
            self.assertEqual(result["at_31"],3)

    def test_headroom_and_alignment(self):
        result=diagnostic.audit()
        self.assertEqual(len(result["comparisons"]),8)
        self.assertEqual(sum(q["comparison"]=="control accepted five"
                             for q in result["comparisons"]),3)
        self.assertEqual([q["passes"] for q in result["headroom"]],[28,27,27])
        for q in result["headroom"]:
            self.assertGreater(q["over_ms"],q["logged_sampling_ms"])
            self.assertLess(q["rate_if_logged_sampling_free"],31)
        for r in result["timing_changes"]:
            self.assertLess(r["stream_ms"],0)
            self.assertGreater(r["ttft_ms"],0)
            self.assertGreater(r["after_ms"],0)
            self.assertGreater(r["full_ms"],0)

    def test_no_silent_count_changes(self):
        log=(study.DATA/"y1xnew/events.txt").read_text(encoding="utf8")
        text=study.first.prior.sections(log)[0]
        report=study.validate_cache(text,"warm",False)
        self.assertEqual(report["scans"],0)
        for key in ("used","ready","released","ahead","err","reread","failed","done","posted","compared","headroom_mib"):
            with self.subTest(field=key):
                changed=re.sub(r"(?m)^((?:V75 |R25 |S51 |S52 |E20 ring )[^\n]*?\b"
                               +key+r"=)\d+",r"\g<1>"+("0" if key=="headroom_mib" else "999999"),text,count=1)
                self.assertNotEqual(changed,text)
                with self.assertRaises(ValueError):
                    study.validate_cache(changed,"warm",False)
        with self.assertRaises(ValueError):
            study.validate_cache(text,"old",False)
        with self.assertRaises(ValueError):
            study.validate_cache(text,"large",False)
        with self.assertRaises(ValueError):
            study.validate_cache(text,"warm",True)


if __name__=="__main__":
    unittest.main()
