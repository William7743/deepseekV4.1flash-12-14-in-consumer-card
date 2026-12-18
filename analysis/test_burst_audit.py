import unittest

from burst_audit import analyze


def row(times, accepted=1, drafted=2):
    return dict(content_ns=times, completion_tokens=len(times), events=len(times),
                accepted=accepted, draft_tokens=drafted)


class BurstAuditTest(unittest.TestCase):
    def test_groups_and_time(self):
        r = analyze(row([1, 2, 5_000_002, 5_000_003, 10_000_003]), 1)
        t = r["thresholds_ms"]["5"]
        self.assertEqual(r["expected_gaps"], 3)
        self.assertEqual(t["gaps"], 2)
        self.assertEqual(t["delta_from_expected"], -1)
        self.assertEqual(t["max_width"], 2)
        self.assertEqual(t["groups_over_cap_plus_one"], 0)
        self.assertEqual(t["large_gap_ns"], 10_000_000)
        self.assertAlmostEqual(t["large_gap_fraction"], 10_000_000 / 10_000_002)
        self.assertEqual(r["thresholds_ms"]["10"]["max_width"], 5)
        self.assertEqual(r["thresholds_ms"]["10"]["groups_over_cap_plus_one"], 1)

    def test_exact_agreement(self):
        r = analyze(row([1, 6_000_001, 12_000_001], accepted=0), 4)
        self.assertEqual(r["thresholds_ms"]["5"]["delta_from_expected"], 0)

    def test_invalid_events(self):
        for times in ([1, 1, 3], [2, 1, 3], [0, 2, 3], [1, True, 3]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                analyze(row(times), 4)
        bad = row([1, 2, 3])
        bad["events"] = 4
        with self.assertRaises(ValueError):
            analyze(bad, 4)

    def test_invalid_counters(self):
        for bad in (row([1, 2, 3], accepted=2), row([1, 2, 3], accepted=1, drafted=0)):
            with self.assertRaises(ValueError):
                analyze(bad, 4)


if __name__ == "__main__":
    unittest.main()
