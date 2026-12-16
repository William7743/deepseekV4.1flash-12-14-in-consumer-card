import unittest
from unittest.mock import patch

import agent_kernels as study


class AgentKernels(unittest.TestCase):
    def test_shortened_calls(self):
        short, larger = list(study.reports())
        self.assertAlmostEqual(short[1]['reduction'],18.88605,4)
        self.assertAlmostEqual(larger[1]['reduction'],36.10016,4)
        rows = study.group('sp16','8192-tail',8192,'tail',[8192,8256])
        self.assertEqual([r['prompt_tokens'] for r in rows],[8324,8324])

    def test_change_excluded(self):
        base = study.group('ref512','2048',2048,'serial',[0,2048,2048])
        after = study.group('b16tail','2048',2048,'serial',[0,2048,2112])
        self.assertTrue(all(a['text_sha256']!=b['text_sha256'] for a,b in zip(base,after)))
        with self.assertRaises(ValueError):
            study.compare(base, after)
        with self.assertRaises(ValueError):
            study.compare(base, [dict(r, text_sha256='a'*64) for r in base])

    def test_isolated_kernels(self):
        self.assertEqual(len(study.attention('pilot')),18)
        self.assertEqual(len(study.attention('guarded')),19)
        self.assertEqual(sum(len(study.index(k)) for k in ['2d','packed','medium']),160)
        values = study.index('medium')
        with patch.object(study,'integers',return_value=values[:-1]),self.assertRaises(ValueError):
            study.index('medium')
