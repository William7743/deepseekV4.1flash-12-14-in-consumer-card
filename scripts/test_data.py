import json
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_data_invariants(self):
        rows = [
            json.loads(line)
            for line in (ROOT / "analysis/data.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(rows), 70)
        self.assertEqual(len({(r["profile"], r["idx"]) for r in rows}), len(rows))
        for tag in ("X", "Y"):
            subset = [r for r in rows if r["task"] == tag]
            self.assertEqual(len(subset), 35)
            self.assertEqual(len({r["output_sha256"] for r in subset}), 1)
        for r in rows:
            self.assertEqual(r["prompt_tokens"], 34)
            self.assertEqual(r["cached_tokens"], 0)
            self.assertEqual(r["completion_tokens"], 32)
            self.assertEqual(len(r["gaps_ms"]), 31)
            self.assertAlmostEqual(
                statistics.mean(r["gaps_ms"]), r["mean_client_itl_ms"], places=5
            )
            self.assertAlmostEqual(
                1000 / r["mean_client_itl_ms"], r["tokens_per_s"], places=5
            )
            self.assertEqual(r["runs_text_sha256"], r["output_sha256"])

    def test_bridge_header(self):
        patch = (ROOT / "patches/0004-musa-packed-bridge.patch").read_text(
            encoding="utf-8"
        )
        header = patch.split("+++ b/ggml/include/s4-bridge.h", 1)[1]
        source = "\n".join(
            line[1:] for line in header.splitlines() if line.startswith("+")
        )
        self.assertEqual(
            source.strip(), (ROOT / "bridge/s4-bridge.h").read_text().strip()
        )


if __name__ == "__main__":
    unittest.main()
