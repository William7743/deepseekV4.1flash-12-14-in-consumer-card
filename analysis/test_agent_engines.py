import json
import unittest
from unittest.mock import patch
import agent_engines as study


class AlternativeEngine(unittest.TestCase):
    def test_counts_and_text(self):
        a, b = (study.engine(name) for name in ('ik-default','ik-jinja'))
        self.assertEqual(a['usage'], [460,397,397])
        self.assertEqual(b['usage'], [462,399,399])
        self.assertEqual(b['cached'], [0,0,394])
        self.assertEqual(a['matched'], [False,False,False])
        self.assertEqual(b['matched'], [True,False,False])
        self.assertAlmostEqual(b['pair_s'],153.247126,5)

    def test_mismatches_cannot_be_relabelled(self):
        rows = study.load(study.D/'engines/ik-jinja.jsonl')
        rows[-1]['matched'] = True
        with patch.object(study, 'load', return_value=rows), self.assertRaises(ValueError):
            study.engine('ik-jinja')

    def test_integration(self):
        self.assertLess(study.integration()['reduction'],0)

    def test_installed_loader(self):
        recorded=json.loads((study.D/'engines/vllm.json').read_text())
        self.assertFalse(recorded['external_plugin'])
        self.assertNotIn('gguf',recorded['formats'])
        self.assertFalse(recorded['architecture_in_gguf'])
        self.assertIn('gguf',recorded['error'][1])
