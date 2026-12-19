"""Check that receipt accounting covers the installed references and the separate repeat."""
import unittest

import verification
import verify_waits
from verification_cost import compare_cost


class StreamAccounting(unittest.TestCase):
    def test_fixed_profiles(self):
        for module in (verification, verify_waits):
            result=module.audit()
            self.assertEqual(len(result["details"]["base"]),3)
            for key in ("old_to_new","base_to_new","base_to_old"):
                self.assertEqual(result["comparisons"][key]["differences"],[])
            for name in ("old","new"):
                for record in result["details"][name]:
                    self.assertEqual(record["output"],128)
                    self.assertAlmostEqual(record["stream_ms"],sum(
                        v["wall_us"] for v in record["counters"]["trace"])/1000)
                    self.assertAlmostEqual(1000*record["code"]["median_http_s"],
                        1000*record["code"]["median_ttft_s"]+record["stream_ms"]+record["close_ms"])
            self.assertEqual(len(compare_cost(result)["cases"]),3)

    def test_repeated_prompt_is_separate(self):
        trial=verify_waits.audit()
        repeat=trial["repeat"]
        self.assertTrue(repeat["known_repeat"])
        self.assertEqual(repeat["case"],"x01")
        self.assertEqual(len(trial["details"]["old"]),3)
        self.assertNotIn("clock77a",[item["tag"] for entries in trial["details"].values() for item in entries])
        self.assertEqual(sum(q["code"]["median_decode_tokens_s"]>=31 for q in trial["details"]["old"]),2)
        self.assertEqual(trial["at_31"],1)
        self.assertFalse(trial["passed"])


if __name__=="__main__":
    unittest.main()
