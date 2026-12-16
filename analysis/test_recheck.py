import json
import tempfile
import unittest
from pathlib import Path

import recheck

ROOT = Path(__file__).resolve().parents[1]


class RecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = recheck.load_jsonl(
            ROOT / "measurements" / "release-streaming.jsonl"
        )

    def write_rows(self, rows):
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".jsonl", delete=False
        )
        with handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def test_real_release_compares_to_itself(self):
        path = ROOT / "measurements" / "release-streaming.jsonl"
        result = recheck.compare(path, path)
        all_group = result["groups"]["all"]
        self.assertEqual(all_group["paired_itl_change_percent"], 0)
        self.assertEqual(
            all_group["paired_itl_change_percent_by_task"], {"X": 0, "Y": 0}
        )
        self.assertIsNotNone(all_group["control"]["read_total_bytes"])
        self.assertIn("last_four", result["groups"])

    def test_four_rows_supported_and_missing_disk_null(self):
        rows = [dict(row) for row in self.release[:4]]
        for row in rows:
            row.pop("read_total_bytes", None)
        path = self.write_rows(rows)
        result = recheck.compare(path, path)
        self.assertEqual(set(result["groups"]), {"all"})
        self.assertIsNone(result["groups"]["all"]["control"]["read_total_bytes"])

    def test_candidate_itl_percent_and_known_speed(self):
        base = [dict(row) for row in self.release[:4]]
        slower = [
            dict(
                row, timestamps_relative_s=[t * 2 for t in row["timestamps_relative_s"]]
            )
            for row in base
        ]
        first = self.write_rows(base)
        second = self.write_rows(slower)
        group = recheck.compare(first, second)["groups"]["all"]
        self.assertAlmostEqual(group["paired_itl_change_percent"], 100)
        self.assertAlmostEqual(
            group["candidate"]["median_decode_tokens_per_s"] * 2,
            group["control"]["median_decode_tokens_per_s"],
        )

    def test_rejects_bad_invariants(self):
        mutations = [
            lambda r: r.update(task="Y"),
            lambda r: r.update(idx=99),
            lambda r: r.update(prompt_tokens=33),
            lambda r: r.update(completion_tokens=31),
            lambda r: r.update(cached_tokens=1),
            lambda r: r.update(timestamps_relative_s=[1] * 31),
            lambda r: r.update(timestamps_relative_s=[float("nan")] + [2] * 31),
            lambda r: r.update(timestamps_relative_s=[2, 1] + [2] * 30),
            lambda r: r.update(output_sha256="0" * 64),
            lambda r: r.update(read_total_bytes=-1),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                rows = [dict(row) for row in self.release[:4]]
                mutate(rows[0])
                with self.assertRaises(recheck.ValidationError):
                    recheck.validate(rows, "fixture", recheck.expected_hashes())

    def test_rejects_unpaired_length(self):
        with self.assertRaises(recheck.ValidationError):
            recheck.validate(self.release[:3], "fixture", recheck.expected_hashes())


if __name__ == "__main__":
    unittest.main()
