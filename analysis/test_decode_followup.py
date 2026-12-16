import unittest

from decode_followup import client, groups, sweep, D


class FollowupChecks(unittest.TestCase):
    def test_windows(self):
        data = client()
        self.assertEqual(len(data), 70)
        for probe, mode, rows in groups(data):
            self.assertEqual(len(rows), 8 if probe == 'short' else 4)
            if mode != 375:
                for row in rows:
                    self.assertFalse(sum(row.get(k, 0) for k in (
                        'read_total_bytes', 'read_prefill_bytes', 'read_decode_bytes')))

    def test_reversed_placements(self):
        rows = sweep(D / 'placement.csv', 36)
        for seq in (rows[6:16], rows[16:30]):
            settings = [k for k, _ in seq]
            self.assertEqual(settings, settings[::-1])
