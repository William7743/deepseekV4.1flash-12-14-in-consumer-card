import unittest
from unittest.mock import patch

import decode_prefix as replay
from decode_tuning import load


class RestoredPrefix(unittest.TestCase):
    def test_warm_windows(self):
        rows = replay.checked()
        measured = [r for r in rows if r['idx'] > 2]
        self.assertEqual(len(measured), 40)
        for r in measured:
            self.assertEqual(r['read_prefill_bytes'] + r['read_decode_bytes'], 0)
            self.assertEqual(r['cached_tokens'], r['level'] - 8)

    def test_changed_reference(self):
        original = load(replay.FIRST)
        for field, value in [('input_sha256', 'bad'), ('cached_tokens', 0), ('draft_tokens', 2),
                             ('read_prompt_bytes', -1), ('timestamps_relative_s', [0] * 32)]:
            records = [dict(r) for r in original]
            records[0][field] = value
            with self.subTest(field=field), patch.object(replay, 'load',
                      side_effect=lambda p: records if p == replay.FIRST else load(p)):
                with self.assertRaises(ValueError):
                    replay.checked()
