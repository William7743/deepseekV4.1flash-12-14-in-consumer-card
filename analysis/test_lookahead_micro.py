import unittest
from lookahead_micro import HERE, chain, dense, read


class ComponentChecks(unittest.TestCase):
    def test_complete(self):
        result = read()
        self.assertEqual(result["ordered"]["candidate_fp32_comparisons"], 3628800)
        self.assertEqual(result["draft"]["outputs"], 148480)

    def test_dropped_and_corrupt_dense_row(self):
        lines = (HERE / "micro/ordered.txt").read_text().splitlines()
        with self.assertRaises(ValueError):
            dense(lines[:-2] + lines[-1:])
        with self.assertRaises(ValueError):
            dense([lines[0][:-1] + "1", *lines[1:]])
        with self.assertRaises(ValueError):
            dense([lines[1], lines[0], *lines[2:]])

    def test_chain_mismatch(self):
        lines = (HERE / "micro/chain.txt").read_text().splitlines()
        lines[1] = lines[1].replace("mismatch 0", "mismatch 1")
        with self.assertRaises(ValueError):
            chain(lines)


if __name__ == "__main__":
    unittest.main()
