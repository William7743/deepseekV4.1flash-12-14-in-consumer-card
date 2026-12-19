"""Offline invariants and input checks. Standard library only."""
import unittest
from pathlib import Path
import csv

from replay import LAYERS, Pool, replay
from check_graph import order_check

BASE = Path(__file__).resolve().parent


def rows(name):
    with (BASE / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def frame(*ids):
    return [ids] + [() for _ in range(LAYERS - 1)]


class Checks(unittest.TestCase):
    def test_duplicate_or_wrong_layer_rejected(self):
        with self.assertRaises(ValueError):
            replay([frame(0, 0)], {})
        with self.assertRaises(ValueError):
            replay([frame(384)], {})

    def test_hit_before_miss(self):
        # A near-capacity hit cannot be lost when the first access misses.
        p = Pool(2, "lru", {})
        self.assertEqual(p.access([0, 1], 0, 0), 2)
        self.assertEqual(p.access([2, 0], 0, 1), 1)
        self.assertEqual(set(p.times), {0, 2})

    def test_prefill_priority(self):
        pre = {0: (1, 1), 1: (4, 2), 2: (8, 8)}
        a, b = Pool(1, "tail", pre), Pool(1, "tail", pre)
        a.seed("recent")
        b.seed("repeat")
        self.assertEqual((set(a.times), set(b.times)), ({0}, {1}))
        self.assertEqual(a.loads, b.loads)
        self.assertEqual(sum(b.loads.values()), 3)

    def test_layer_capacity(self):
        stream = [frame(*range(12))] * 2
        self.assertEqual(replay(stream, {}, cap=40)["misses"], 12)
        self.assertEqual(replay(stream, {}, cap=40, separate=True)["misses"], 23)

    def test_no_future_seed(self):
        pre = {0: (2, 1), 1: (1, 1)}
        for policy in ("lru", "tail", "turn", "busy"):
            first = replay([frame(0, 2)], pre, policy, cap=1)
            later = replay([frame(0, 2), frame(1, 3)], pre, policy, cap=1)
            self.assertEqual(first["first"], later["first"])
            self.assertEqual(first["first"], 2)

    def test_profiles_separate(self):
        data = rows("counters.csv")
        self.assertEqual([r["case"] for r in data], ["p01", "p02", "p03", "p04"])
        for key, expected in (("process_bytes", 37670342656), ("direct_path_reads", 10463),
                              ("prior_read_and_prefill", 2097), ("aio_done", 9812),
                              ("aio_harvests", 8722), ("long_1_bytes", 0), ("long_2_bytes", 0)):
            self.assertEqual(sum(int(r[key]) for r in data), expected)
        counts = rows("layers.csv")
        self.assertEqual(sum(int(r["visits"]) for r in counts), 4360)
        self.assertEqual((counts[-1]["visits"], counts[-1]["host_later"]), ("720", "717"))
        self.assertEqual(len(rows("work.csv")), 91)

    def test_full_sweep(self):
        data = rows("replay.csv")
        self.assertEqual(len(data), 64)
        for n in ("6550", "8200", "9580", "10000"):
            group = {r["policy"]: r for r in data if r["resident"] == n and r["case"] == "interval"}
            self.assertEqual(len(group), 8)
            self.assertEqual(len({r["uses"] for r in group.values()}), 1)
            self.assertEqual(group["arrival"]["seeded"], group["repeat"]["seeded"])
            if n == "8200":
                self.assertEqual([int(float(group[label]["first"])) for label in
                                  ("shared", "seeded", "arrival", "repeat")], [23, 11, 14, 10])
                self.assertEqual([int(float(group[label]["misses"])) for label in
                                  ("arrival", "repeat")], [715, 713])

    def test_order_validation(self):
        on = "EARLY67 early=1 tokens=6 route=5 mix=9 post=14 comb=19 use=21"
        off = "EARLY67 early=0 tokens=1 route=19 mix=5 post=9 comb=14 use=21"
        self.assertTrue(order_check(on, True))
        self.assertTrue(order_check(off, False))
        for bad in ("", off, on.replace("mix=9", "mix=-1"), on.replace("use=21", "use=18")):
            with self.assertRaises(RuntimeError):
                order_check(bad, True)


if __name__ == "__main__":
    unittest.main()
