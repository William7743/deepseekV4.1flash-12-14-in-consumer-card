"""Audit independent first coding requests. Each process has exactly one."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from continuation_pairs import read_jsonl
from schedule_pairs import load_phase, row_metrics
from lookahead_report import paired, require, summarize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from compare_agentx import digest  # noqa: E402
import fresh_switch_cases as fresh  # noqa: E402

DATA = REPO / "measurements" / "switch-intervals"
LOCK = "b60397a74f05c37b9b53b9a53b5e88b7395a93ea7027487bedccdcf13985805f"


def frozen(directory=DATA):
    raw = (directory / "frozen34.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == LOCK, "frozen configuration changed")
    obj = json.loads(raw)
    src = (REPO / "scripts/fresh_switch_cases.py").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(src).hexdigest() == obj["questions"], "different case definitions")
    order = [
        (i, arm)
        for i in range(1, 5)
        for arm in (("base", "new") if i in (1, 4) else ("new", "base"))
    ]
    require([(v["group"], v["arm"]) for v in obj["runs"]] == order, "unexpected run order")
    for trial in obj["runs"]:
        require(
            trial["profile"] == obj["baseline" if trial["arm"] == "base" else "candidate"],
            "build mismatch",
        )
        require(
            trial["learn"] == "L,L,L" and trial["exposure"] == f"u0{trial['group']},L",
            "unexpected switch sequence",
        )
        require(
            trial["append"] == ("A256,A1536" if trial["group"] == 4 else ""), "unexpected appendix"
        )
    return obj


def validate(rows, trial, phase):
    load_phase(rows)
    sequence = [
        (i, w, j)
        for i, w in enumerate(trial[phase].split(","))
        for j in ([1, 2] if w == "L" else [1])
    ]
    require(
        sequence == [(r["trial"], r["workload"], r["index"]) for r in rows],
        "wrong order, extra or missing request",
    )
    require(phase != "exposure" or len(rows) == 3, "expected one code request and one long pair")
    for r in rows:
        require(
            r["mode"] == trial["tag"]
            and r["epoch"] == {"learn": 1, "exposure": 10, "append": 35}[phase] + r["trial"],
            "phase mismatch",
        )
        require(
            0 < r["headers_ns"] <= r["content_ns"][0]
            and r["through_body_ns"] >= r["issue_offset_ns"] + r["total_ns"],
            "clock mismatch",
        )
        w = r["workload"]
        if w == "L" and r["restore_ms"] is None:
            require(
                r.get("quota_window_ns", 0) > 0 and r["issue_offset_ns"] > 0,
                "expected sampler and separate issue clock",
            )
        else:
            require((r["restore_ms"] > 0) == (w == "L" or w.startswith("A")), "restore mismatch")
        if w == "L":
            require(
                r["prompt_tokens"] == 132227
                and r["cached_tokens"] in (132159, 132223)
                and r["completion_tokens"] == (63 if r["index"] == 1 else 44),
                "invalid long request",
            )
        elif w in ("A256", "A1536"):
            require(
                r["prompt_tokens"] == 132159 + int(w[1:])
                and r["cached_tokens"] == 132159
                and r["completion_tokens"] == 48,
                "invalid appended input",
            )
        else:
            require(
                phase == "exposure"
                and r["trial"] == 0
                and w in fresh.CASES
                and r["payload_sha256"] == digest(fresh.payload(w)),
                "wrong coding case",
            )
            require(
                r["cached_tokens"] == 0 and 1 < r["completion_tokens"] <= 128,
                "code requires no prompt reuse and at least two events",
            )
        require(r["completion_tokens"] > 1 + r["accepted"], "invalid acceptance")
    return rows


def verify_quota(rows, path):
    """Cross-check the sampling window with the separately rounded CSV value."""
    with path.open(encoding="utf8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(len(samples) == len(rows), "quota sidecar length changed")
    for row, sample in zip(rows, samples):
        require(
            (row["workload"], row["trial"], row["index"])
            == (sample["workload"], int(sample["trial"]), int(sample["index"])),
            "quota sample order changed",
        )
        ns = row.get("quota_window_ns")
        require(
            type(ns) is int
            and 0 < ns < row["through_body_ns"]
            and round(ns / 1e6, 3) == float(sample["ms"]),
            "incorrect quota interval",
        )
        require(
            int(sample["periods"]) >= int(sample["throttled"]) >= 0
            and abs(1000000 * float(sample["cpu_ms"]) / ns - float(sample["cores"])) < 0.002,
            "inconsistent CPU counters",
        )


def read_test(directory=DATA):
    obj = frozen(directory)
    sessions = json.loads((directory / "session-checks34.json").read_text())
    require(
        [x["tag"] for x in sessions] == [x["tag"] for x in obj["runs"]], "unexpected process checks"
    )
    for check, run in zip(sessions, obj["runs"]):
        n = 6 if run["append"] else 4
        require(
            check["expected"] == check["restored_checkpoints"] == check["restored_draft"] == n
            and check["clean_shutdown"]
            and check["ring_read_failures"] == 0
            and check["shared_overlap_observed"] == (run["arm"] == "new"),
            "missing restore or execution check",
        )
    pairs = {"learn": [], "exposure": [], "append": []}
    periods = {}
    rows = {}
    for run in obj["runs"]:
        prefix = directory / run["tag"]
        for phase in pairs:
            if run[phase]:
                x = list(read_jsonl(prefix / (phase + ".jsonl")))
                rows[run["group"], run["arm"], phase] = validate(x, run, phase)
                if phase in ("learn", "exposure"):
                    verify_quota(x, prefix / (phase + ".quota.csv"))
        periods[run["tag"]] = round(
            sum(
                r["total_ns"] for ph in pairs if run[ph] for r in rows[run["group"], run["arm"], ph]
            )
            / 1e9,
            6,
        )
    for group in range(1, 5):
        for phase in pairs:
            if phase == "append" and group != 4:
                continue
            left, right = (rows[group, arm, phase] for arm in ("base", "new"))
            paired(left, right)
            pairs[phase].extend(zip(left, right))
    code = [p for p in pairs["exposure"] if p[0]["workload"] != "L"]
    long = [p for p in pairs["exposure"] if p[0]["workload"] == "L"]
    require(
        len(code) == 4 and len({a["payload_sha256"] for a, b in code}) == 4,
        "expected four independent cases",
    )
    agg = {
        "code": summarize(code),
        "long": summarize(long),
        "long_pair": summarize([p for p in long if p[0]["index"] == 2]),
    }
    for i, n in sorted({(x["index"], x["cached_tokens"]) for x, y in long}):
        agg[f"L{i}_{n}"] = summarize(
            [p for p in long if (p[0]["index"], p[0]["cached_tokens"]) == (i, n)]
        )
    for p in pairs["append"]:
        agg[p[0]["workload"]] = summarize([p])
    individual = []
    for a, b in code:
        n = a["completion_tokens"] - 1
        cycles = n - a["accepted"]
        min_cycles = (n + 4) // 5  # each target pass can emit one token plus at most four accepted
        require(cycles >= min_cycles and a["draft_tokens"] <= 4 * cycles, "wrong proposal cap")
        dt = (b["content_ns"][-1] - b["content_ns"][0]) / 1e6
        individual.append(
            {
                "name": a["workload"],
                "input": a["prompt_tokens"],
                "output": n + 1,
                "base": row_metrics(a),
                "new": row_metrics(b),
                "accepted": a["accepted"],
                "proposed": a["draft_tokens"],
                "cycles": cycles,
                "measured_ms_per_cycle": dt / cycles,
                "fewest_possible_cycles": min_cycles,
                "tokens_per_cycle": n / cycles,
                "rate_at_fewest_cycles_holding_ms_fixed": 1000 * n / (min_cycles * (dt / cycles)),
                "budget_ms_per_cycle": 1000 * n / (31 * cycles),
                "required_time_reduction": max(0, 1 - 1000 * n / (31 * dt)),
            }
        )
    gates = {
        "code_mean_interval": agg["code"]["trial"]["median_itl_ms"]
        < agg["code"]["base"]["median_itl_ms"],
        "long_rate": agg["long"]["trial"]["median_decode_tokens_s"]
        >= agg["long"]["base"]["median_decode_tokens_s"],
        "long_pair_elapsed": agg["long_pair"]["trial"]["median_with_restore_s"]
        <= agg["long_pair"]["base"]["median_with_restore_s"],
    }
    return {
        "matched": {key: len(x) for key, x in pairs.items()},
        "groups": agg,
        "cases": individual,
        "period_http_s": periods,
        "deployment_checks": gates,
        "target_reached": agg["code"]["trial"]["rate_ge_31"] == 4,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(read_test(parser.parse_args().data), indent=2, allow_nan=False))
