import unittest
from agentx_events import extract, micros
from agentx_slot import check


class SlotTiming(unittest.TestCase):
    def setUp(self):
        self.start = "0.06.291.566 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0"
        self.end = "1.31.619.020 I slot      release: id  0 | task 0 | stop processing: n_tokens = 2079, truncated = 0"

    def test_export(self):
        self.assertEqual(extract(["unrelated", self.start, self.end], 1), [
            dict(dispatch_us=0, release_us=85327454, slot_tokens=2079)])
        self.assertEqual(micros("1.00.05.321.789"), 3605321789)
        for lines in ([self.start, self.start, self.end], [self.end], [self.start],
                      [self.start,self.end[:-1]+"1"], [self.start,self.end.replace("task 0","task 3")]):
            with self.assertRaises(ValueError):
                extract(lines, 1)

    def test_slot(self):
        result = dict(id_slot=0, n_restored=134000, n_read=999,
                      filename="fixture.bin", timings={"restore_ms":312.2})
        self.assertEqual(check("restore", result, 999, 131072),
                         dict(action="restore", tokens=134000, size=999, server_ms=312.2))
        for change in [dict(n_restored=131071),dict(n_read=998),dict(id_slot=1)]:
            with self.assertRaises(ValueError):
                check("restore", dict(result, **change), 999, 131072)


if __name__ == "__main__":
    unittest.main()
