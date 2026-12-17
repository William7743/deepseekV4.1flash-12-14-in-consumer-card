"""Tests for switching windows using public receipts and synthetic clocks."""

import copy
import statistics
import unittest

from switch_windows import references, summarize


def phase(workloads):
    rows = []
    for trial, workload in enumerate(workloads):
        offset = 1_000_000_000
        for index in ((1, 2) if workload == "L" else (1,)):
            row = copy.deepcopy(references()[workload, index])
            row.update(workload=workload, trial=trial, epoch=trial * 3 - 8,
                       issue_offset_ns=offset, through_body_ns=offset + row["total_ns"] + 10,
                       read_bytes=100, prefill_bytes=70, decode_bytes=30, slot_read_bytes=40,
                       restore_ms=0.0)
            offset = row["through_body_ns"] + 20
            rows.append(row)
    return rows


class SwitchWindowsTest(unittest.TestCase):
    def test_complete_phase_and_all_costs(self):
        rows = phase(["C", "C", "L", "L", "C"])
        result = summarize(rows, before="L")
        groups = {(g["workload"], g["index"], g["kind"]): g for g in result["requests"]}
        self.assertEqual(groups["C", 1, "switch"]["requests"], 2)
        self.assertEqual(groups["C", 1, "repeat"]["requests"], 1)
        self.assertEqual(groups["L", 2, "switch"]["requests"], 1)
        self.assertEqual(groups["L", 2, "repeat"]["requests"], 1)
        group = groups["C", 1, "switch"]
        self.assertEqual(group["read_bytes"], 200)
        self.assertAlmostEqual(group["max_after_last_text_s"],
                               max((r["total_ns"] - r["content_ns"][-1]) / 1e9 for r in (rows[0], rows[-1])))
        self.assertEqual(group["slot_read_bytes"], 80)
        self.assertEqual(len(group["decode_tokens_s"]), 2)
        self.assertEqual(group["min_decode_tokens_s"], min(group["decode_tokens_s"]))
        self.assertEqual(group["count_at_least_21"], sum(r >= 21 for r in group["decode_tokens_s"]))
        trial_groups = result["trials"]
        self.assertEqual(sum(g["read_bytes"] for g in trial_groups), len(rows) * 100)
        self.assertEqual(sum(g["prefill_bytes"] + g["decode_bytes"] for g in trial_groups),
                         len(rows) * 100)
        self.assertEqual(sum(g["setup_ns"] + g["between_requests_ns"] + g["request_wall_ns"]
                             for g in trial_groups),
                         sum(r["through_body_ns"] for r in rows if
                             r["workload"] == "C" or r["index"] == 2))
        long = [r for r in rows if r["workload"] == "L" and r["index"] == 1][0]
        switch = next(g for g in trial_groups if g["workload"] == "L" and g["kind"] == "switch")
        self.assertEqual(switch["median_first_text_s"],
                         (long["issue_offset_ns"] + long["content_ns"][0]) / 1e9)

    def test_initial_and_repeat(self):
        result = summarize(phase(["L", "L"]))
        self.assertEqual({g["kind"] for g in result["requests"]}, {"initial", "repeat"})
        self.assertEqual(summarize(phase(["C"]), before="C")["requests"][0]["kind"], "repeat")

    def test_restore_accounted_once_outside_the_two_requests(self):
        rows = phase(["L"])
        for row in rows:
            row.update(slot_read_bytes=457320868, restore_ms=700.0)
        report = summarize(rows, before="C")
        summary = report["trials"][0]
        self.assertEqual(summary["slot_read_bytes"], 457320868)
        self.assertEqual(summary["read_bytes"], 200)
        self.assertEqual(summary["total_storage_bytes"], 457321068)
        self.assertEqual(summary["recorded_restore_ms"], 700)
        self.assertEqual(report["requests"][1]["slot_read_bytes"], 0)
        rows[0]["restore_ms"] = 1001
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_invalid_fields(self):
        for field, value in [
            ("workload", "X"), ("epoch", True), ("slot_read_bytes", -1),
            ("prefill_bytes", 69), ("decode_bytes", -1), ("issue_offset_ns", -1),
            ("through_body_ns", 0), ("payload_sha256", "a" * 64),
            ("text_sha256", "b" * 64), ("draft_tokens", 999), ("accepted", 1),
            ("cached_tokens", 1), ("events", 1), ("content_ns", [1]),
        ]:
            with self.subTest(field=field):
                rows = phase(["C"])
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    summarize(rows)

    def test_invalid_sequences(self):
        cases = []
        rows = phase(["L"])
        cases.extend([[], rows[:1], rows[1:], rows[::-1], rows + rows])
        rows = phase(["L", "C"])
        for field, value in [("epoch", 99), ("mode", "different"), ("slot_read_bytes", 900),
                             ("issue_offset_ns", 0), ("workload", "C")]:
            changed = copy.deepcopy(rows)
            changed[1][field] = value
            cases.append(changed)
        rows = phase(["C", "C"])
        rows[1]["epoch"] = rows[0]["epoch"]
        cases.append(rows)
        rows = phase(["C", "C"])
        rows[1]["trial"] = 2
        cases.append(rows)
        for rows in cases:
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            summarize(phase(["C"]), before="unknown")

    def test_other_code_tasks_use_separate_historical_references(self):
        for key in "PSX":
            row = phase(["C"])[0]
            row.update(references()[key, 1])
            row["workload"] = key
            result = summarize([row], before="L")
            self.assertEqual(result["requests"][0]["kind"], "switch")
            row["workload"] = "C"
            with self.assertRaisesRegex(ValueError, "public reference mismatch"):
                summarize([row], before="L")

    def test_ram_cache_conditions_never_pool(self):
        rows = phase(["L", "C", "L"])
        rows[-1]["cached_tokens"] = 132223
        with self.assertRaisesRegex(ValueError, "public reference mismatch"):
            summarize(rows, before="C")
        for row in rows:
            row["mode"] = "auto-ram"
        report = summarize(rows, before="C")
        long2 = [x for x in report["requests"] if x["index"] == 2]
        self.assertEqual([x["cached_tokens"] for x in long2], [132159, 132223])
        self.assertEqual([x["requests"] for x in long2], [1, 1])
        self.assertEqual(len([x for x in report["trials"] if x["workload"] == "L"]), 2)

    def test_metrics_include_slow_and_cold_requests(self):
        rows = phase(["C", "C", "C"])
        rows[1]["content_ns"] = [t * 10 for t in rows[1]["content_ns"]]
        rows[1]["done_ns"] *= 10
        rows[1]["total_ns"] *= 10
        rows[1]["through_body_ns"] = rows[1]["issue_offset_ns"] + rows[1]["total_ns"]
        group = next(g for g in summarize(rows)["requests"] if g["kind"] == "repeat")
        self.assertEqual(group["requests"], 2)
        self.assertEqual(group["read_bytes"], 200)
        self.assertAlmostEqual(group["min_decode_tokens_s"],
                               min(group["decode_tokens_s"]))
        self.assertAlmostEqual(group["median_decode_tokens_s"],
                               statistics.median(group["decode_tokens_s"]))


if __name__ == "__main__":
    unittest.main()
