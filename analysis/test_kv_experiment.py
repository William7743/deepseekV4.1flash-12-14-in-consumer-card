"""Integrity checks for the S4000 single-user KV data."""

import copy
import unittest
from kv_experiment import (
    BASE,
    LEVELS,
    load,
    check_identities,
    check_scores,
    compare,
    by_cell,
    validate,
)


class TestKVPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = load(BASE, "half")
        cls.first = load(BASE, "by-position")

    def test_input_identity(self):
        check_identities({"initial": self.first, "overlap": self.pilot})
        x = copy.deepcopy(self.pilot)
        x[-1]["output_sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            check_identities({"initial": self.first, "overlap": x})

    def test_scores(self):
        self.assertEqual(check_scores(BASE / "scores.txt"), 6193152)

    def test_counter_tampering(self):
        v = next(x for x in self.pilot if x["mode"] == "dynamic" and x["pair"] == 1)
        for k, n in [
            ("pages", 0),
            ("cap", 3450),
            ("epoch", 1),
            ("live", 3490),
            ("refused", 1),
            ("heads", 0),
        ]:
            x = copy.deepcopy(v)
            x["telemetry"][k] = n
            with self.assertRaises(ValueError):
                validate(x)

    def test_sweep(self):
        rows = load(BASE, "grid")
        self.assertEqual(len(rows), 36)
        for h in (16, 32, 48, 64):
            r = compare(rows, "dynamic", h)
            self.assertEqual(len(r["pairs"]), 6)
            self.assertTrue(all(x["matched"] for x in r["pairs"]))
        self.assertEqual(
            sum(x["zero_read"] for x in compare(rows, "dynamic", 64)["pairs"]), 5
        )

    def test_counterbalanced(self):
        rows = load(BASE, "confirm")
        self.assertEqual(len(rows), 70)
        codes = dict(host="0", dynamic="1", spare="2")
        for n in LEVELS:
            current = [r for r in rows if r["level"] == n]
            self.assertEqual(
                [(r["mode"], r["heads"]) for r in current if not r["pair"]],
                [("check", 48), ("host", 48)],
            )
            self.assertEqual(
                "".join(codes[r["mode"]] for r in current if r["pair"]), "012210201102"
            )
        for mode in ("dynamic", "spare"):
            audit = compare(rows, mode, 48)
            self.assertEqual(len(audit["pairs"]), 20)
            self.assertTrue(all(row["matched"] for row in audit["pairs"]))
        self.assertEqual(len(by_cell(rows)), 15)

    def test_growth(self):
        data = load(BASE, "growth")
        self.assertEqual(tuple(v["level"] for v in data), LEVELS)
        self.assertTrue(all(v["mode"] == "dynamic" for v in data))
        self.assertEqual(
            [v["telemetry"]["cap"] for v in data], [3448, 3448, 3446, 3446, 3446]
        )
        self.assertEqual(sum(v["telemetry"]["evict"] for v in data), 4)

    def test_plain(self):
        runs = {
            name: load(BASE, name)
            for name in (
                "by-position",
                "half",
                "grid",
                "long8",
                "growth",
                "confirm",
                "plain",
            )
        }
        self.assertEqual(len(runs["plain"]), 20)
        self.assertEqual(check_identities(runs), {n: 1 for n in LEVELS})
        self.assertEqual(sum(len(r) for r in runs.values()), 211)


if __name__ == "__main__":
    unittest.main()
