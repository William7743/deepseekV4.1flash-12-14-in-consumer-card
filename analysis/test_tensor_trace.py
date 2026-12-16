"""Tests for the independent operator trace audit."""

import io
import tempfile
import unittest
from pathlib import Path

import tensor_trace as trace


def sample():
    group = """G 382
0 MUL_MAT weight 0 10 0 0
G 4993
0 MUL_MAT_ID .attn_q_b.weight 3 20 2 5
1 MUL_MAT blk.attn_q_b.weight 0 11 0 0
2 MUL_MAT blk.attn_output_a.weight 0 12 0 0
3 MUL_MAT blk.attn_output_b.weight 0 13 0 0
4 MUL_MAT blk.ffn_shexp.weight 0 14 0 0
5 MUL_MAT blk.ffn_gate_inp.weight 0 15 0 0
6 FLASH_ATTN_EXT - 0 16 0 0
7 ADD - 0 17 0 0
G 25
0 ADD - 0 4 0 0
"""
    return group * 13


class TraceTests(unittest.TestCase):
    def test_reconstruct(self):
        steps, routers = trace.reconstruct(io.StringIO(sample()), "test")
        self.assertEqual(len(steps), 13)
        self.assertEqual(
            steps[0],
            dict(
                profile="test",
                step=1,
                routed_us=20,
                query_b_us=11,
                output_ab_us=25,
                shared_us=14,
                router_us=15,
                attention_us=16,
                other_us=17,
                draft_us=10,
                aux_us=4,
            ),
        )
        self.assertEqual(
            routers[0],
            dict(
                profile="test",
                step=1,
                blocks=1,
                gpu_pairs=3,
                total_pairs=2160,
                wall_us=20,
                last_barrier_us=2,
                finish_us=5,
                before_finish_us=13,
            ),
        )
        self.assertEqual(routers[-1]["step"], 13)

    def test_bad_traces_rejected(self):
        for bad in (
            sample().replace("G 4993", "G 4992", 1),
            sample().replace("0 MUL_MAT_ID", "-1 MUL_MAT_ID", 1),
            sample().replace("3 20 2 5", "3 1 2 5", 1),
            sample().replace("3 20 2 5", "3 20 2", 1),
            sample().replace("0 MUL_MAT weight", "0 MUL_MAT weight", 1)[:-8],
            sample() + "G 25\n0 ADD - 0 1 0 0\n",
        ):
            with self.subTest(prefix=bad[:70]), self.assertRaises(ValueError):
                trace.reconstruct(io.StringIO(bad), "test")

    def test_csv_mismatch_and_duplicate_rejected(self):
        steps, _ = trace.reconstruct(io.StringIO(sample()), "test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.csv"
            import csv

            with path.open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=trace.STEP_FIELDS)
                writer.writeheader()
                writer.writerows(steps)
            trace.check_table(path, trace.STEP_FIELDS, steps)
            steps[0]["routed_us"] += 1
            with self.assertRaisesRegex(ValueError, "routed_us"):
                trace.check_table(path, trace.STEP_FIELDS, steps)
            with path.open("a", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=trace.STEP_FIELDS)
                writer.writerow(steps[0])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                trace.check_table(path, trace.STEP_FIELDS, steps)

    def test_real_measurements(self):
        self.assertEqual(trace.audit(), (6, 78, 78))


if __name__ == "__main__":
    unittest.main()
