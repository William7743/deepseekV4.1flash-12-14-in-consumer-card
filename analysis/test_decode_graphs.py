import unittest

from decode_graphs import coding, traces, short
from decode_prefix import FIRST, LEVELS, checked
from decode_tuning import summarize


class GraphTests(unittest.TestCase):
    def test_active_device_time_and_expert_cost(self):
        cold, warm = traces()
        self.assertGreater(cold['experts'], warm['experts'])
        self.assertLess(abs(cold['device'] - warm['device']), 1)
        self.assertEqual(len(short()), 24)

    def test_client_pairs(self):
        data = coding()
        self.assertEqual(len(data), 16)
        self.assertEqual(data[0]['read_decode_bytes'], 26277400576)
        self.assertEqual(data[2]['read_decode_bytes'], 0)
        self.assertEqual(summarize(data[4:])['read_gb'], 0)
        for x, y in zip(data[4::2], data[5::2]):
            a, b = sorted([x, y], key=lambda r: r['graph'])
            self.assertEqual([a['graph'], b['graph']], [0, 7])
            self.assertLess(summarize([b])['tpot_ms'], summarize([a])['tpot_ms'])

    def test_reverse_order(self):
        rows = checked(FIRST.parent / 'prefix-retest.jsonl', (127, 119, 0, 119, 119, 0, 119, 0, 0, 119),
                       tuple(reversed(LEVELS)))
        self.assertEqual(len(rows), 50)
        self.assertEqual(summarize([r for r in rows if r['idx'] > 2])['read_gb'], 0)
