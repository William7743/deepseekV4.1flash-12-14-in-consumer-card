import hashlib
import unittest

import routes


class RoutesTest(unittest.TestCase):
    def test_weighted_coverage(self):
        x, cx = routes.load("X")
        y, cy = routes.load("Y")
        self.assertEqual((len(x), sum(cx.values()), len(cx)), (15, 7733, 2691))
        self.assertEqual((len(y), sum(cy.values()), len(cy)), (13, 6906, 2478))
        self.assertEqual(len(cx.keys() & cy.keys()), 1170)
        self.assertEqual(routes.coverage(cx, cy), (3832, 6906))
        self.assertEqual(routes.coverage(cy, cx), (4226, 7733))

    def test_plans_match_experiment_in_order(self):
        for name, digest in (
            ("X", "1b54b60ef588b4ff4125122a7cf757c39049094471ea08cfa210752b78ba2cde"),
            ("Y", "5effed2de8bc7252d1e86ff8ed9873a0f92218935628d363320dfff4b8eaa404"),
        ):
            pairs = routes.plan(routes.load(name)[1])
            raw = "".join(f"{layer} {expert}\n" for layer, expert in pairs).encode(
                "ascii"
            )
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)

    def test_duplicate_positions_and_repeat_forwards(self):
        layer = list(range(6)) * 3
        data = [[layer] * 40] * 2
        counts = routes.frequencies(data)
        self.assertEqual(len(counts), 240)
        self.assertEqual(sum(counts.values()), 480)

    def test_bad_input(self):
        frame = [list(range(6))] * 39
        for first in (
            [0] * 6,
            [0, 1, 2, 3, 4, 384],
            [0, 1, 2, 3, 4, 5.0],
            list(range(18)),
        ):
            with self.assertRaises(ValueError):
                routes.frequencies([[first] + frame])


if __name__ == "__main__":
    unittest.main()
