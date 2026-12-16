import sys
import unittest
from pathlib import Path

from mupti_summary import verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'mupti'))
from read_trace import union_ns


class TraceChecks(unittest.TestCase):
    def test_nested_and_duplicate_spans(self):
        self.assertEqual(union_ns([(1, 5), (1, 5), (8, 12), (2, 4), (9, 13)]), 9)
        self.assertEqual(union_ns([(11, 29), (5, 19), (8, 16)]), 24)
        self.assertEqual(union_ns([]), 0)

    def test_profiling_trials(self):
        a, b, c, d = verify()
        self.assertEqual(a['kernels'] - b['kernels'], 24)
        self.assertEqual(a['waits'] - b['waits'], 8)
        self.assertEqual(c['kernels'], d['kernels'])
        self.assertLess(d['movement_ns'], c['movement_ns'])

    def test_captured_replay(self):
        import csv
        from mupti_summary import D
        with (D / 'graph-probe.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 17)
        self.assertTrue(all(int(r['duration_ns']) > 0 for r in rows))
        launches = [r['correlation'] for r in rows if 'GraphLaunch' in r['name']]
        kernels = [r['correlation'] for r in rows if r['name'] == 'increment']
        self.assertEqual(len(set(launches)), 5)
        self.assertCountEqual(kernels, launches*2)
