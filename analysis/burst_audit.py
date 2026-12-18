"""Offline audit of client receipt gaps in first coding requests.

Groups split at gaps >= the threshold. They are observable client groups only.
Decode time here spans the first through last content event.
"""
import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "measurements"
THRESHOLDS_MS = (5, 10, 20, 40, 80)


def counter(row, key):
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {key}")
    return value


def analyze(row, cap):
    if type(cap) is not int or cap < 1:
        raise ValueError("invalid cap")
    n = counter(row, "completion_tokens")
    events = counter(row, "events")
    accepted = counter(row, "accepted")
    drafted = counter(row, "draft_tokens")
    times = row.get("content_ns")
    if (not isinstance(times, list) or n != events or len(times) != n or n < 2
            or any(type(t) is not int or t <= 0 for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("invalid content events")
    if accepted > drafted or accepted >= n - 1:
        raise ValueError("invalid acceptance")
    gaps = [b - a for a, b in zip(times, times[1:])]
    elapsed = sum(gaps)
    expected = n - 1 - accepted
    results = {}
    for ms in THRESHOLDS_MS:
        large = [gap for gap in gaps if gap >= ms * 1_000_000]
        widths = [1]
        for gap in gaps:
            if gap >= ms * 1_000_000:
                widths.append(1)
            else:
                widths[-1] += 1
        results[str(ms)] = {
            "gaps": len(large), "delta_from_expected": len(large) - expected,
            "max_width": max(widths), "groups_over_cap_plus_one": sum(w > cap + 1 for w in widths),
            "large_gap_ns": sum(large), "large_gap_fraction": sum(large) / elapsed,
        }
    return {"tokens": n, "accepted": accepted, "drafted": drafted, "cap": cap,
            "expected_gaps": expected, "decode_ns": elapsed, "thresholds_ms": results}


def audit(data=DATA):
    data = Path(data)
    plan = json.loads((data / "async-experts" / "frozen52.json").read_text(encoding="utf8"))
    if plan.get("mode") not in ("width", "strict"):
        raise ValueError("unknown async mode")
    requests = []
    for family, prefix, arms in (
            ("async-experts", "i", ("base", "new")),
            ("routed-flow", "v", ("base", "new", "wide"))):
        for group in range(1, 5):
            for arm in arms:
                tag = f"{prefix}{group}x{arm}"
                path = data / family / tag / "exposure.jsonl"
                rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
                        if line.strip()]
                code = [r for r in rows if r.get("workload") == f"{prefix}{group:02}"]
                if len(code) != 1 or code[0].get("mode") != tag or code[0].get("trial") != 0 or code[0].get("index") != 1:
                    raise ValueError(f"invalid coding identity: {path}")
                cap = 5 if arm == "wide" or (family == "async-experts" and arm == "new"
                                              and plan["mode"] == "width") else 4
                try:
                    result = analyze(code[0], cap)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                requests.append({"source": str(path.relative_to(data)), **result})
    summary = {}
    for ms in THRESHOLDS_MS:
        key = str(ms)
        items = [r["thresholds_ms"][key] for r in requests]
        summary[key] = {
            "agree": sum(x["delta_from_expected"] == 0 for x in items),
            "width_violations": sum(x["groups_over_cap_plus_one"] for x in items),
            "max_width": max(x["max_width"] for x in items),
            "pooled_large_gap_fraction": sum(x["large_gap_ns"] for x in items) /
                                         sum(r["decode_ns"] for r in requests),
        }
    return {"requests_count": len(requests), "summary_ms": summary, "requests": requests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps(audit(args.data), separators=(",", ":"), allow_nan=False))
