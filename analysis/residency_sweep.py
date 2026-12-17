"""Recheck the single-slot experiment from redacted, client-side receipts."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from continuation_pairs import (
    MATCH_FIELDS,
    metrics,
    read_jsonl,
    summarize_pairs,
    validate_row,
)

DATA = Path(__file__).resolve().parents[1] / "measurements" / "residency"
KV_ORDER = ["base", "tail", "tail", "base", "tail", "base", "base", "tail"]
BRANCH_ORDER = [
    "restore",
    "resident",
    "resident",
    "restore",
    "resident",
    "restore",
    "restore",
    "resident",
]
SWEEP = [
    "w2p54base",
    "w4p54base",
    "w4p54graph",
    "w4p54pair",
    "w4p54both",
    "w4p67both",
    "w4p67base",
    "w2p67base",
]
TWO = ("w2p54base", "w2p67base")
GRAPH = ("w4p67base", "w4p67graph")
BOTH = ("w4p67base", "w4p67both")


def check_order(rows, order, indices, start=0):
    expected = [
        (trial, index, mode)
        for trial, mode in enumerate(order, start)
        for index in indices
    ]
    if [(r["trial"], r["index"], r["mode"]) for r in rows] != expected:
        raise ValueError("incomplete trial or unexpected order")
    for row in rows:
        validate_row(row)


def compare(rows, labels, indices=(1,)):
    order = [labels[0] if x == "base" else labels[1] for x in KV_ORDER]
    check_order(rows, order, indices)
    answer = summarize_pairs(rows, control=labels[0])
    for rec in answer["pairs"]:
        if any(x.startswith("mismatch_") for x in rec["reasons"]):
            raise ValueError("payload, reply, lengths or draft counters changed")
    groups = answer["groups"]
    for g in groups:
        if g["retained_pairs"] == 0:
            raise ValueError("no matched zero-read pair")
        a, b = g["control"], g["candidate"]
        g["rate_change_pct"] = 100 * (
            b["median_decode_tokens_s"] / a["median_decode_tokens_s"] - 1
        )
        rr = [r for r in rows if r["index"] == g["index"]]
        # Keep the primary matched statistic and the complete window distinct.
        g["all"] = {m: metrics([r for r in rr if r["mode"] == m]) for m in labels}
        diffs = []
        for first, second in zip(rr[::2], rr[1::2]):
            if first["read_bytes"] or second["read_bytes"]:
                continue
            x, y = (first, second) if first["mode"] == labels[0] else (second, first)
            diffs.append(metrics([y])["median_itl_ms"] - metrics([x])["median_itl_ms"])
        g["paired_itl_delta_ms"] = diffs
    return groups


def verify_coding(rows, references):
    for r in rows:
        ref = references[int(r["mode"][1])]
        if (
            r["payload_sha256"] != ref["input_sha256"]
            or r["text_sha256"] != ref["output_sha256"]
            or any(
                r[k] != ref[k]
                for k in (
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                    "draft_tokens",
                    "accepted",
                )
            )
        ):
            raise ValueError(
                "coding reply or verification work differs from historical recording"
            )


def branches(rows):
    check_order(
        rows[:8], ["setup", "resident-setup", "restore-setup", "resident-setup"], [1, 2]
    )
    data = rows[8:]
    check_order(data, BRANCH_ORDER, [1, 2], 4)
    refs = {}
    times = {}
    for x, y in zip(data[::2], data[1::2]):
        if (
            x["restore_ms"] != y["restore_ms"]
            or x["slot_read_bytes"] != y["slot_read_bytes"]
            or x["through_body_ns"] > y["issue_offset_ns"]
            or (x["mode"] == "resident") != (x["restore_ms"] == 0)
        ):
            raise ValueError("inconsistent session timing")
        for r in (x, y):
            if (
                r["prompt_tokens"] != 132227
                or r["cached_tokens"] != 132223
                or r["completion_tokens"] != {1: 63, 2: 44}[r["index"]]
                or r["through_body_ns"] < r["issue_offset_ns"] + r["total_ns"]
                or r["issue_offset_ns"] < r["restore_ms"] * 1e6
                or r["read_bytes"]
                or r["slot_read_bytes"]
            ):
                raise ValueError("different branch reuse, storage or time boundaries")
            key = tuple(r[k] for k in MATCH_FIELDS)
            if key != refs.setdefault(r["index"], key):
                raise ValueError("branch work changed")
        times.setdefault(x["mode"], []).append(
            (
                x["restore_ms"] * 0.001,
                (x["issue_offset_ns"] + x["content_ns"][0]) * 1e-9,
                y["through_body_ns"] * 1e-9,
            )
        )
    return {
        name: dict(
            zip(("restore_s", "first_text_s", "both_done_s"), map(median, zip(*v)))
        )
        for name, v in times.items()
    }


def kernel_report(root):
    groups = {}
    checked = differences = 0
    for test in (1, 2, 3):
        with (root / f"adapt-{test}.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        keys = set()
        for r in rows:
            key = "/".join((r["case"], r["keys"], r["positions"]))
            if key in keys:
                raise ValueError("duplicate kernel case")
            keys.add(key)
            expected = (
                int(r["keys"])
                * int(r["positions"])
                * (4 + 2 * int(r["repeats_per_arm"]))
            )
            if expected != int(r["values_checked"]):
                raise ValueError("incomplete oracle sweep")
            checked += expected
            differences += int(r["differences"])
            groups.setdefault(key, []).append(
                (float(r["serial_us"]), float(r["overlap_us"]))
            )
    if differences or len(groups) != 20 or any(len(v) != 3 for v in groups.values()):
        raise ValueError("missing or inexact kernel outputs")
    result = {}
    for k, pairs in groups.items():
        old, new = map(median, zip(*pairs))
        if not all(math.isfinite(t) and t > 0 for x in pairs for t in x):
            raise ValueError("invalid timing")
        result[k] = dict(
            serial_us=old, overlap_us=new, time_saved_pct=100 * (1 - new / old)
        )
    with (root / "dense.csv").open(encoding="utf8") as f:
        dense = list(csv.DictReader(f))
    if len(dense) != 24 or any(int(r["diff"]) for r in dense):
        raise ValueError("dense result mismatch")
    for n in range(1, 7):
        selected = [r for r in dense if int(r["positions"]) == n]
        if [r["wide_graph"] for r in selected] != ["0", "1", "1", "0"]:
            raise ValueError("wrong dense order")
        old, new = [
            median(float(r["p50_us"]) for r in selected if r["wide_graph"] == m)
            for m in ("0", "1")
        ]
        result[f"projection/{n}"] = dict(
            serial_us=old, graph_us=new, time_saved_pct=100 * (1 - new / old)
        )
    return dict(checked=checked, differences=differences, cases=result)


def route_coverage(path):
    """Use only full five-position coding groups, away from prompt and draft graphs."""
    with path.open(encoding="utf8") as stream:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    chosen = [r for r in rows if r["positions"] == 5 and r["mask"] == 99967]
    if not chosen:
        raise ValueError("missing four-proposal graph counters")
    for r in chosen:
        if not (
            0
            <= r["selected_assignments"]
            <= r["ready_assignments"]
            <= r["all_assignments"]
            == r["calls"] * 30
            and r["fused"] <= r["calls"]
        ):
            raise ValueError("inconsistent expert counts")
    totals = {
        k: sum(r[k] for r in chosen)
        for k in chosen[0]
        if k not in ("positions", "mask")
    }
    totals["ready_pct"] = 100 * totals["ready_assignments"] / totals["all_assignments"]
    totals["selected_pct"] = (
        100 * totals["selected_assignments"] / totals["all_assignments"]
    )
    return totals


def fixed_profile(folder, reference):
    primer = list(read_jsonl(folder / "code-prime.jsonl"))
    rows = list(read_jsonl(folder / "code.jsonl"))
    short = list(read_jsonl(folder / "xy.jsonl"))
    check_order(primer, ["static"] * 4, [1])
    check_order(rows, ["static"] * 6, [1])
    check_order(short, ["static"] * 4, [1, 2])
    for r in primer + rows:
        if (
            r["payload_sha256"] != reference["input_sha256"]
            or r["text_sha256"] != reference["output_sha256"]
            or any(
                r[k] != reference[k]
                for k in (
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                    "draft_tokens",
                    "accepted",
                )
            )
        ):
            raise ValueError(
                "fixed coding run differs from the original four-proposal task"
            )
    if any(r["read_bytes"] for r in rows):
        raise ValueError("unexpected storage in fixed coding measurement")
    result = {
        "first": metrics(primer[:1]),
        "warm": metrics(rows),
        "all": metrics(primer + rows),
    }
    for i in (1, 2):
        g = [r for r in short if r["index"] == i]
        if any(
            r["prompt_tokens"] != 34
            or r["completion_tokens"] != 32
            or r["cached_tokens"] != 0
            for r in g
        ):
            raise ValueError("short prompt shape changed")
        if len({tuple(r[k] for k in MATCH_FIELDS) for r in g}) != 1:
            raise ValueError("short answer changed")
        result[f"short_{i}_last_two"] = metrics(g[-2:])
    return result


def report(root=DATA):
    refs = {
        r["mode"]: r
        for r in read_jsonl(root.parent / "decode/proposals/coding.jsonl")
        if r["round"] >= 37 and r["mode"] in (2, 4)
    }
    base = {
        r["index"]: r
        for r in read_jsonl(root.parent / "continuation/guarded/long.jsonl")
    }
    output = {
        "kernels": kernel_report(root / "kernels"),
        "fixed": fixed_profile(root / "fixed", refs[4]),
    }
    for phase in ("long-first", "code-first"):
        folder = root / phase
        long = list(read_jsonl(folder / "kv-pairs.jsonl"))
        for r in long:
            if any(r[k] != base[r["index"]][k] for k in MATCH_FIELDS):
                raise ValueError("long continuation differs from guarded reference")
        d = {
            "history": compare(long, ("base", "tail"), (1, 2)),
            "routes": route_coverage(folder / "route-counts.csv"),
        }
        for name, labels in (
            ("graph-check", GRAPH),
            ("two-check", TWO),
            ("joint-check", BOTH),
        ):
            if name == "joint-check" and phase == "long-first":
                continue
            recs = list(read_jsonl(folder / (name + ".jsonl")))
            verify_coding(recs, refs)
            d[name] = compare(recs, labels)[0]
            if name == "joint-check":
                # A CPU build overlapped the pair in trials 4 and 5.
                # Leave the complete series in place and show a sensitivity check too.
                d[name]["without_build_pair"] = {
                    m: metrics(
                        [r for r in recs if r["mode"] == m and r["trial"] not in (4, 5)]
                    )
                    for m in labels
                }
        trial = list(read_jsonl(folder / "code-sweep.jsonl"))
        check_order(trial, SWEEP + SWEEP[::-1], [1])
        verify_coding(trial, refs)
        d["screen"] = {
            label: metrics([r for r in trial if r["mode"] == label]) for label in SWEEP
        }
        output[phase] = d
    output["branch"] = branches(list(read_jsonl(root / "long-first/branches.jsonl")))
    rows = list(read_jsonl(root / "restored/recheck.jsonl"))
    check_order(rows, ["static"] * 4, (1, 2))
    if any(any(r[k] != base[r["index"]][k] for k in MATCH_FIELDS) for r in rows):
        raise ValueError("original service did not reproduce the expected work")
    restore = json.loads((root / "restored/restore.json").read_text(encoding="utf8"))
    if (
        restore["action"] != "restore"
        or restore["tokens"] != 132270
        or restore["size"] != 457320868
    ):
        raise ValueError("incomplete restore")
    output["restored"] = {
        str(i): metrics([r for r in rows if r["index"] == i and r["trial"] >= 2])
        for i in (1, 2)
    }
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    r = report()
    if args.json:
        print(json.dumps(r, indent=2, allow_nan=False))
        return
    print("Kernel FP32 comparisons", r["kernels"]["checked"])
    print(
        "Fixed coding build, first and warm tokens/s",
        *(round(r["fixed"][k]["median_decode_tokens_s"], 3) for k in ("first", "warm")),
    )
    for phase in ("long-first", "code-first"):
        print(
            phase, "already GPU-ready", round(r[phase]["routes"]["ready_pct"], 2), "%"
        )
        for name in ("history", "graph-check", "two-check", "joint-check"):
            item = r[phase].get(name)
            if not item:
                continue
            for g in item if isinstance(item, list) else [item]:
                print(
                    name,
                    g["index"],
                    g["retained_pairs"],
                    "pairs",
                    " -> ".join(
                        "%.3f" % g[side]["median_decode_tokens_s"]
                        for side in ("control", "candidate")
                    ),
                    "tok/s",
                    "p95",
                    " -> ".join(
                        "%.2f" % g[side]["p95_gap_ms"]
                        for side in ("control", "candidate")
                    ),
                    "ms",
                )
    print("Complete branch times", r["branch"])


if __name__ == "__main__":
    main()
