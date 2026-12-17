from pathlib import Path
import tempfile
import unittest
import agent_panels as panels


class PanelChecks(unittest.TestCase):
    def test_published_matrices(self):
        result = panels.report()
        self.assertEqual(512568, result["diagnostics"][1]["verified_group_rows"])
        self.assertEqual(58, sum(g["n"] for g in result["grouped"].values()))
        original, staged = result["transfer_ms"]["4096x512"]
        self.assertAlmostEqual((266.01+259.89)/2, original, places=2)
        self.assertLess(staged, original)

    def test_mismatch_or_lost_row(self):
        source = (panels.BASE/"sweep1.csv").read_text().splitlines(True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.csv"
            for bad in (source[:-1], source[:-1]+[source[1]],
                        source[:1]+[source[1].replace(",0,0\n", ",1,0\n")]+source[2:]):
                path.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    panels.matrices(path, "sweep1")

    def test_do_not_mix_warmups(self):
        for field in ("resident", "repeat", "gpu", "original", "mode"):
            data = panels.matrices(panels.BASE/"transfer.csv", "transfer")
            data[2][field] += 1
            with self.assertRaises(ValueError):
                panels.transfers(data)
