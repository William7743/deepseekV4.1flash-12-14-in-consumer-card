"""Guard against counting changed responses or moved workload settings as gains."""

import json
import csv
import tensor_placement as tp
from tensor_validation import process_reads, mixed, numerical, engram
import unittest
from tensor_validation import DATA, extended, schedule, validate_replay, load_jsonl
import tensor_results as tr


def comparisons(name="compat"):
    return json.loads((DATA / f"agentx-{name}.json").read_text(encoding="utf8"))


class CaptureTests(unittest.TestCase):
    def test_short_inputs(self):
        profiles = tr.captures()
        self.assertGreaterEqual(len(profiles), 10)
        self.assertTrue(all(p["last four"]["requests"] == 4 for p in profiles.values()))
        self.assertGreater(len(tr.steps()), 0)
        self.assertGreater(len(tr.kernel_records()), 0)

    def test_coding(self):
        for name in ("longbase", "longcompat", "pagerext", "longexclusive", "longmany"):
            s = extended(load_jsonl(DATA / f"{name}.jsonl"))
            self.assertEqual(3, s["matched"])
            self.assertGreater(s["p95_ms"], 0)
        with self.assertRaisesRegex(ValueError, "Output changed"):
            extended(load_jsonl(DATA / "longtc.jsonl"))

    def test_recording_errors(self):
        for key, value in [
            ("cached_tokens", 1),
            ("read_decode_bytes", -1),
            ("timestamps_relative_s", [1] * 128),
            ("input_sha256", "0" * 64),
            ("idx", 3),
        ]:
            rows = load_jsonl(DATA / "longbase.jsonl")
            rows[0][key] = value
            with self.assertRaises(ValueError):
                extended(rows)

    def test_replay(self):
        self.assertTrue(all(validate_replay(comparisons())))
        self.assertTrue(all(validate_replay(comparisons("aligned"))))
        for rejected in ["cpu-order", "many"]:
            self.assertEqual(
                validate_replay(comparisons(rejected), False), [True, False, False]
            )
            with self.assertRaisesRegex(ValueError, "Text changed"):
                validate_replay(comparisons(rejected))

    def test_replay_integrity(self):
        for field, value in [
            ("request_error_rate", 1),
            ("output_token_throughput", 2),
            ("time_to_first_token", 1),
            ("inter_token_latency", 1),
            ("observation_duration_s", 0),
        ]:
            p = comparisons()
            p["candidate"]["summary"][field] = value
            with self.assertRaises(ValueError):
                validate_replay(p)
        for field, value in [
            ("trace", "changed"),
            ("payload_sha256", "f" * 64),
            ("usage_prompt_cache_read_tokens", 0),
            ("usage_completion_tokens", 2),
        ]:
            p = comparisons()
            p["candidate"]["samples"][2][field] = value
            with self.assertRaises(ValueError):
                validate_replay(p)

    def test_process_counters(self):
        captures = {
            f.stem.removeprefix("agentx-"): json.loads(f.read_text())
            for f in DATA.glob("agentx-*.json")
        }
        with (DATA / "agentx-process.csv").open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(process_reads(data, captures)), 8)
        self.assertEqual(
            captures["final"]["candidate"], captures["reverse"]["candidate"]
        )
        self.assertTrue(all(validate_replay(captures["reverse"])))
        for bad in (
            data[1:],
            data + data[:1],
            [dict(data[0], client_exit=1)] + data[1:],
        ):
            with self.assertRaises(ValueError):
                process_reads(bad, captures)

    def test_observed_placement(self):
        f = tp.read_frames()
        m = tp.describe(f)
        self.assertEqual(
            (m["distinct"], m["shared"], m["assignments"]), (7097, 2426, 36480)
        )
        self.assertAlmostEqual(m["positions_with_reuse"], 0.45337171052631575)
        rows = tp.placement(f)
        self.assertEqual(rows[0]["slots"], 3450)
        self.assertEqual(rows[1]["eligible"], rows[2]["eligible"])
        self.assertLessEqual(rows[1]["eligible"], m["hindsight_static_ceiling"])
        self.assertLess(rows[0]["eligible"], rows[1]["eligible"])

    def test_engram(self):
        self.assertTrue(all(validate_replay(comparisons("engram"))))
        self.assertEqual(numerical()[:2], (75, 4987648))
        self.assertEqual(engram()[80]["requests"], 8)
        self.assertEqual(extended(load_jsonl(DATA / "eg-long.jsonl"))["matched"], 3)

    def test_mixed(self):
        fixed, adaptive = mixed()
        self.assertEqual(fixed["after"]["requests"], 2)
        self.assertEqual(adaptive["coding"]["matched"], 3)

    def test_sweep(self):
        rows = load_jsonl(DATA / "tune.jsonl")
        self.assertEqual(len(schedule(rows)), 7)
        for field, value in [("cap", 69), ("multi", 5), ("read_total_bytes", 1)]:
            rows = load_jsonl(DATA / "tune.jsonl")
            rows[10][field] = value
            with self.assertRaises(ValueError):
                schedule(rows)


if __name__ == "__main__":
    unittest.main()
