import unittest
from hybrid import summarize
from widths import datasets


class WidthTests(unittest.TestCase):
    def test_match_all_replies_and_clean_tail(self):
        data = datasets()
        self.assertEqual(list(data), [3, 2, 5, 4])
        self.assertEqual(sum(map(len, data.values())), 32)
        for width, expected in [(2, 82.30), (3, 90.30), (4, 94.09), (5, 98.46)]:
            final = data[width][-2:]
            self.assertEqual([r["read_total_bytes"] for r in final], [0, 0])
            self.assertAlmostEqual(summarize(final)[0], expected, places=2)

    def test_matched_selection(self):
        data = datasets()
        for count in (2, 4, 8):
            itls = {n: summarize(group[-count:])[0] for n, group in data.items()}
            self.assertEqual(min(itls, key=itls.get), 2)
