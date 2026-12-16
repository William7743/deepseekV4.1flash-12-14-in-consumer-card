import unittest
from unittest.mock import patch

import agent_ttot as ax
import decode_transfer as transfer


class TestEndToEnd(unittest.TestCase):
    def test_pairs(self):
        rows = {(k, t): r for k, t, r in ax.snapshots()}
        self.assertAlmostEqual(rows['wide', 'first']['pair'], 37.6328, places=4)
        self.assertLess(rows['decode', 'reuse']['pair'], rows['wide', 'reuse']['pair'])
        self.assertGreater(rows['decode', 'first']['pair'], rows['wide', 'first']['pair'])
        self.assertGreater(ax.pairs('profiler', 'trace')['pair'], 50)
        for key in ['trace', 'plain']:
            self.assertGreater(ax.pairs('standard', key)['pair'], 0)

    def test_finished_stream(self):
        row = ax.load(ax.D/'wide/direct.jsonl')[1]
        result = ax.timing(row)
        self.assertAlmostEqual(result['ttot'], result['ttft']+result['content']+result['drain'])
        for field, value in [('done_ns', row['total_ns']+1), ('events', 0), ('cached_tokens', -1)]:
            with self.assertRaises(ValueError):
                ax.timing(dict(row, **{field: value}))

    def test_profiles(self):
        self.assertEqual([len(ax.graphs(n)) for n in [11, 12]], [66, 193])
        self.assertGreater(ax.prefill(11, [1])['experts'], 21)
        self.assertEqual(ax.diagnostic(), [False, True])
        rows = ax.graphs(10)
        rows[1]['begin_ns'] = 0
        with patch.object(ax, 'records', return_value=rows), self.assertRaises(ValueError):
            ax.graphs(10)

    def test_transfer(self):
        rows = transfer.load(transfer.D/'transfer.jsonl')
        self.assertEqual(len(transfer.validate(rows)), 5)
        self.assertEqual(len(list(transfer.table())), 20)
        with self.assertRaises(ValueError):
            transfer.validate(rows[:-1])
        rows[1]['output_sha256'] = '0'*64
        with self.assertRaises(ValueError):
            transfer.validate(rows)
