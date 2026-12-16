from unittest import TestCase

from decode_cycles import check_coding
from decode_sweeps import pairs, read, summary, synthetic


class Checks(TestCase):
    def test_budget(self):
        runs = list(check_coding())
        self.assertEqual([n for n, _ in runs], [5, 6])
        for n, d in runs:
            self.assertEqual(d['cycles'], 51)
            self.assertAlmostEqual(d['budget'], 127000 / 51 / 70)
            self.assertLess(d['graph_total'], d['observed'])
            self.assertGreater(d['experts'], d['budget'])

    def test_projections(self):
        data = synthetic()
        self.assertEqual(sum(int(v['elements']) for case in data for v in read(case)), 10569728)
        ab = data['projection-input']
        self.assertLess(ab[2, 0, 3], ab[0, 0, 3])
        experts = data['expert-writes']
        self.assertLess(experts[2, 2304, 12], experts[0, 2304, 12])
        self.assertGreater(experts[2, 5120, 18], experts[0, 5120, 18])

    def test_workers(self):
        rows = list(summary(pairs('workers')))
        self.assertEqual(len(rows), 8)
        self.assertFalse(any(row['read_bytes'] for _, _, row in rows))

    def test_staging(self):
        grouped = list(summary(pairs('staging')))
        self.assertEqual(len(grouped), 12)
        self.assertEqual(sum(x['read_bytes'] for _, _, x in grouped), 577536)
        self.assertEqual([(name, mode) for name, mode, x in grouped if x['read_bytes']], [('code', 15)])

    def test_page_check_counts(self):
        data = read('residency-work')
        self.assertEqual(len(data), 272)
        for origin in ('cpu', 'gpu'):
            series = [r for r in data if r['where'] == origin]
            records = [series[i:i+34] for i in range(0, len(series), 34)]
            totals = []
            for i, group in enumerate(records):
                self.assertEqual([int(r['target_graph']) for r in group], list(range(1, 35)))
                self.assertTrue(all(int(r['round']) == 5+i and int(r['mode']) == (16, 31)[i%2] for r in group))
                self.assertFalse(any(int(r['misses']) for r in group))
                totals.append(sum(int(r['skips']) + int(r['queries']) for r in group))
            self.assertEqual(totals, [19803 if origin == 'cpu' else 9318]*4)
