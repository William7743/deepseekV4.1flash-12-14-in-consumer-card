import io
import unittest

import overlap


def record(begin, end, reads=(), compute=(), layer=0, nt=2, mode=0):
    return overlap.HEADER.pack(
        begin, end, layer, nt, len(reads), len(compute), mode
    ) + b"".join(overlap.PAIR.pack(*pair) for pair in (*reads, *compute))


def report(data, windows="begin 1 C 0 10 100\n"):
    rows, ordered = overlap.read_windows(io.StringIO(windows))
    overlap.aggregate(io.BytesIO(data), ordered)
    return rows


class OverlapTests(unittest.TestCase):
    def test_unions_and_intersection(self):
        (row,) = report(
            record(
                10,
                50,
                [(10, 20), (15, 25), (25, 30), (30, 30)],
                [(18, 23), (22, 35), (40, 45)],
            )
        )
        self.assertEqual((row.records, row.preads, row.chunks), (1, 4, 3))
        self.assertEqual(
            (
                row.layer_ns,
                row.read_ns,
                row.compute_ns,
                row.intersection_ns,
                row.stream_ns,
            ),
            (40, 20, 22, 12, 90),
        )
        self.assertEqual(row.mode, "barrier")

    def test_windows_gaps_and_partial_records(self):
        windows = "on1 2 d05 1 60 90\noff1 1 L 0 10 40\n"
        data = (
            record(5, 12)
            + record(12, 20)
            + record(25, 40)
            + record(41, 50)
            + record(55, 65)
            + record(70, 80, mode=1)
        )
        second, first = report(data, windows)
        self.assertEqual((first.records, first.layer_ns, first.stream_ns), (2, 23, 30))
        self.assertEqual((second.records, second.mode), (1, "early"))
        (empty,) = report(b"")
        self.assertEqual((empty.mode, empty.records, empty.stream_ns), ("", 0, 90))

    def test_invalid_records(self):
        valid = record(10, 20, [(12, 15)], [(15, 19)])
        cases = [
            valid[:4],
            valid[:-1],
            valid[: overlap.HEADER.size + 2],
            record(20, 10),
            record(10, 20, layer=40),
            record(10, 20, nt=0),
            record(10, 20, nt=7),
            record(10, 20, mode=2),
            record(10, 20, [(9, 11)]),
            record(10, 20, compute=[(18, 17)]),
            record(10, 20) + record(19, 25),
            record(10, 20) + record(20, 25, mode=1),
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                report(data)

    def test_invalid_windows(self):
        cases = [
            "bad 1 C 0 1 2",
            "begin 1 bad 0 1 2",
            "begin -1 C 0 1 2",
            "begin 1 C 0 3 2",
            "begin 1 C 0 1",
            "begin 1 C 0 1 4\nlearn 1 L 0 3 5",
        ]
        for windows in cases:
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                report(b"", windows)


if __name__ == "__main__":
    unittest.main()
