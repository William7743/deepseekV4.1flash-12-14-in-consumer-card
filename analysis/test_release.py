import unittest

import release
from hybrid import summarize


class ReleaseTests(unittest.TestCase):
    def test_serving_results(self):
        rows = release.validate()
        self.assertEqual(sum(x["read_total_bytes"] for x in rows[-4:]), 0)
        self.assertEqual(sum(x["read_total_bytes"] for x in rows), 21053648896)
        self.assertEqual(
            tuple(round(x, 2) for x in summarize(rows[-4:])), (81.99, 190.26, 12.25)
        )
        self.assertEqual(
            tuple(round(x, 2) for x in summarize(rows)), (88.01, 655.66, 11.36)
        )
