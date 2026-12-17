"""Local tests of the 1214 weight-page diagnostic."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
import zlib

import weight_pages as pages


class WeightPageTest(unittest.TestCase):
    def test_match_exact_1214_shards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            draft = root / "draft.gguf"
            for i in range(1, 7):
                (root / f"model-1214-Q2_K_S-{i:05d}-of-00006.gguf").touch()
            files = list(pages.model_files(root, draft))
            self.assertEqual([label for label, _ in files], [f"target-{i}" for i in range(1, 7)] + ["draft"])
            (root / "second-1214-Q2_K_S-00006-of-00006.gguf").touch()
            with self.assertRaises(ValueError):
                list(pages.model_files(root, draft))
            files[0][1].unlink()
            with self.assertRaises(ValueError):
                list(pages.model_files(root, draft))

    @unittest.skipUnless(sys.platform == "linux" and os.sysconf("SC_PAGE_SIZE") == pages.PAGE,
                         "Linux mincore with 4 KiB pages")
    def test_page_map_preserves_unaligned_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = bytes(range(256)) * 49 + b"end"
            path = root / "fixture"
            path.write_bytes(data)
            pages.snapshot([("target", path)], root / "first")
            flags = zlib.decompress((root / "first" / "target").read_bytes())
            self.assertEqual(len(flags), (len(data) + pages.PAGE - 1) // pages.PAGE)
            self.assertEqual(path.read_bytes(), data)
            with self.assertRaises(FileExistsError):
                pages.snapshot([("target", path)], root / "first")


if __name__ == "__main__":
    unittest.main()
