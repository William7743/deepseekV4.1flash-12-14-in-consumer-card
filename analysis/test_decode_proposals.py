import unittest
from unittest.mock import patch
import decode_proposals as study


class TestProposals(unittest.TestCase):
    def test_order_and_outputs(self):
        self.assertEqual([len(study.samples(s)) for s in study.SECTIONS], [41, 33, 60])
        for i in range(4):
            self.assertEqual(set(study.ORDER[i*6:i*6+6]), set(study.PANEL))

    def test_cycle_accounting(self):
        results = dict(study.traces())
        self.assertEqual([(r['accepted'], r['cycles'], r['full']) for r in results.values()],
                         [(76, 51, 50), (86, 41, 40), (92, 35, 34)])
        self.assertAlmostEqual(results[9]['budget'], 127000 / 70 / 35)
        self.assertLess(results[9]['expert_wait_ms'], results[9]['full_expert_ms'])

    def test_profile_mismatch(self):
        original = study.records

        def mismatch(name):
            rows = original(name)
            if name == 'expert-waits-8.csv':
                rows[0]['graph'] = 5
            return rows

        with patch.object(study, 'records', side_effect=mismatch):
            with self.assertRaisesRegex(ValueError, 'expert intervals'):
                list(study.traces())

    def test_panel(self):
        code = dict(study.panel('coding'))
        short = dict(study.panel('short'))
        self.assertEqual(code[4]['wins'], 4)
        self.assertEqual(code[4]['n'], 4)
        self.assertGreater(code[4]['p95_gap_ms'], code[2]['p95_gap_ms'])
        self.assertEqual(short[2]['n'], 8)
        self.assertEqual(code[2]['wins'], 0)
        self.assertEqual(short[2]['wins'], 0)
