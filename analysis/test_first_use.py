"""Exercise first-use analysis with copies of public receipt metadata."""

import copy
import unittest

from first_use import request_metrics, summarize, validate_phase
from switch_windows import ram_references, references


def phase(codes=("d01", "d05"), ram=False):
    refs = references()
    long_refs = ram_references() if ram else {i: refs["L", i] for i in (1, 2)}
    rows = []
    for n, code in enumerate(codes):
        for trial, workload, sources in (
            (2 * n, code, [refs["C", 1]]),
            (2 * n + 1, "L", [long_refs[1], long_refs[2]]),
        ):
            offset = 0
            for index, source in enumerate(sources, 1):
                row = copy.deepcopy(source)
                row.update(
                    trial=trial,
                    epoch=trial + 10,
                    workload=workload,
                    index=index,
                    mode="test_mode",
                    restore_ms=0,
                    slot_read_bytes=0,
                    prefill_bytes=0,
                    decode_bytes=row["read_bytes"],
                    issue_offset_ns=offset,
                    through_body_ns=offset + row["total_ns"],
                )
                offset = row["through_body_ns"]
                rows.append(row)
    return rows


class FirstUseTests(unittest.TestCase):
    def test_complete(self):
        a = phase()
        result = summarize(a, copy.deepcopy(a), expected=["d01", "d05"])
        self.assertTrue(result["comparable"])
        self.assertEqual(len(result["coding"]), 2)
        self.assertEqual(len(result["long"]), 4)
        self.assertEqual(result["run"]["control"]["coding_cases"], 2)
        self.assertEqual(result["long"][0]["delta"]["median_ttot_s"], 0)

    def test_mixed_cache_never_pooled(self):
        a = phase()
        b = phase()
        b[1:3] = phase(ram=True)[1:3]
        result = summarize(a, b)
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["long"][0]["delta"])
        self.assertEqual(len(result["long_summary"]), 4)

    def test_code_mismatch_retained(self):
        a = phase()
        b = phase()
        b[0]["text_sha256"] = "0" * 64
        result = summarize(a, b)
        self.assertFalse(result["comparable"])
        self.assertEqual(len(result["coding"]), 2)
        self.assertIsNone(result["coding"][0]["delta"])

    def test_long_reference_mismatch_both_sides(self):
        a = phase()
        a[1]["accepted"] = 0
        result = summarize(a, copy.deepcopy(a))
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["long"][0]["delta"])

    def test_code_draft_can_change(self):
        a = phase()
        b = phase()
        b[0]["draft_tokens"] += 1
        self.assertTrue(summarize(a, b)["comparable"])

    def test_bad_structure_and_clocks(self):
        for field, value in (
            ("epoch", 10),
            ("trial", 4),
            ("index", 2),
            ("issue_offset_ns", -1),
            ("read_bytes", 123),
            ("mode", "BAD"),
            ("through_body_ns", 0),
        ):
            with self.subTest(field=field):
                rows = phase()
                rows[1][field] = value
                with self.assertRaises(ValueError):
                    validate_phase(rows)
        with self.assertRaises(ValueError):
            validate_phase([])
        with self.assertRaises(ValueError):
            validate_phase(phase()[:-1])

    def test_expected_and_heldout(self):
        with self.assertRaises(ValueError):
            validate_phase(phase(), expected=["d05", "d01"])
        with self.assertRaises(ValueError):
            validate_phase(phase(), require_heldout=True)
        codes = [f"h{i:02}" for i in range(1, 13)]
        self.assertEqual(len(validate_phase(phase(codes), require_heldout=True)), 24)

    def test_early_stop(self):
        rows = phase()
        row = rows[0]
        row["content_ns"] = row["content_ns"][:2]
        row["events"] = row["completion_tokens"] = 2
        self.assertIsNotNone(request_metrics(row)["median_decode_tokens_s"])
        validate_phase(rows)


if __name__ == "__main__":
    unittest.main()
