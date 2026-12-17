"""Independent checks of the Linux counter snapshots."""
from pathlib import Path
import tempfile
import unittest

from hold_memory import COLUMNS, summarize_memory


class MemoryTest(unittest.TestCase):
    def test_observed_release(self):
        capture = Path(__file__).resolve().parents[1] / "measurements/adaptive/anchor-code/activity.csv"
        summary = summarize_memory(capture)
        self.assertEqual(summary["samples"], 343)
        self.assertEqual(summary["final_locked_kib"], summary["initial_locked_kib"])
        self.assertGreater(summary["peak_locked_kib"], 60 * (1 << 20))

    def test_incomplete_or_invalid_samples(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "test.csv"
            for last in ["1,41,11,9,10,1,130,72,1", "1,51,11,9,10,1,130,72,0",
                         "0,41,11,9,10,1,130,72,0", "1,41,11"]:
                path.write_text(",".join(COLUMNS) + "\n0,41,11,9,10,1,100,71,0\n" + last + "\n")
                with self.assertRaises(ValueError):
                    summarize_memory(path)


if __name__ == "__main__":
    unittest.main()
