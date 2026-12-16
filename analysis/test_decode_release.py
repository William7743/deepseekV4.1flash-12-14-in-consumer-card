import hashlib
import unittest

from decode_release import release, kernels, SOURCE
from decode_tuning import summarize


class ReleaseTests(unittest.TestCase):
    def test_verified_run(self):
        streams, kv, held = release()
        self.assertEqual((sum(map(len, streams.values())), len(kv), len(held)), (28, 20, 3))
        for rows in streams.values():
            self.assertEqual(summarize(rows[-4:])['read_gb'], 0)
        self.assertEqual(summarize([r for r in kv if r['idx'] > 1])['read_gb'], 0)

    def test_patch_identity(self):
        for name, sha in (
                ('decode.patch', 'f4021a89fdb62f51c3c0e1e097892511a5d8aa5a6c40a4f26a29e468649b6d33'),
                ('graphs.patch', 'dc8ada91aa813f49044e7dbcd3fbfa4baf1f0d646c544d4b22b7961ed72eafdd')):
            self.assertEqual(hashlib.sha256((SOURCE / name).read_bytes()).hexdigest(), sha)

    def test_packed_experts_and_projection_chain(self):
        self.assertEqual(kernels(), 370944)
