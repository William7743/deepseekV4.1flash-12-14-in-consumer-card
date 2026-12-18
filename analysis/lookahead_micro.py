"""Validate component tests on the S4000. Times are microseconds, not model rates."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parents[1] / "measurements/lookahead"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dense(lines):
    lines = list(lines)
    require(lines and lines.pop() == "mismatches 0", "missing final check")
    times = defaultdict(list)
    samples = 0
    layout = {40: (19664, 1, 11472), 128: (1024, 8, 320),
              256: (5120, 1, 1952), 160: (4608, 1, 0)}
    it = iter(lines)
    for t in (5, 3, 1, 2, 4, 6):
        for blocks, (rows, groups, start) in layout.items():
            for rep in range(4):
                for mode in ((0, 6, 7) if rep in (0, 3) else (7, 6, 0)):
                    v = next(it, "").split()
                    require(len(v) == 12 and v[0] == "Q8"
                            and tuple(map(int, v[1:8])) == (rep, blocks, rows, groups, t, 0, mode)
                            and v[-1] == "0", "failed or missing dense row")
                    dt = float(v[8])
                    require(0 < dt <= float(v[9]) < 1e6 and float(v[10]) > 0, "invalid timing")
                    times[t, blocks, mode].append(dt)
                    if mode:
                        samples += groups*(rows-start)*t
    require(next(it, None) is None, "unexpected dense result")
    return {"rows": len(lines), "candidate_fp32_comparisons": samples,
            "us_by_width_blocks_mode": {f"{t}_{n}_{m}": median(v)
                                        for (t, n, m), v in sorted(times.items())}}


def chain(lines):
    it = iter(lines)
    times = defaultdict(list)
    for mask in (0, 14, 78, 238, 238, 78, 14, 0):
        require(next(it, "") == f"E27_Q8_MASK={mask}", "missing build flag")
        for t in range(1, 7):
            row = re.fullmatch(rf"AB T{t} p50 ([\d.]+)us p95 ([\d.]+)us rel 0 mismatch 0/{5120*t}",
                               next(it, ""))
            require(row and 0 < float(row[1]) <= float(row[2]) < 1e6, "chain mismatch")
            times[mask, t].append(float(row[1]))
    require(next(it, "") == "mismatches 0" and next(it, None) is None, "invalid run footer")
    return {f"{mask}_{t}": median(v) for (mask, t), v in times.items()}


def draft(rows):
    totals = defaultdict(lambda: [0, 0])
    expected = [(n, w, o) for n in (5120, 2304) for w in range(1, 5) for o in (0, 3)]
    seen = []
    count = 0
    for row in rows:
        n, w, offset = [int(row[k]) for k in ("columns", "active", "offset")]
        seen.append((n, w, offset))
        outputs = (2304 if n == 5120 else 5120)*w
        require(int(row["outputs"]) == outputs and int(row["errors"]) == 0
                and row["exception"] == "fallback", "draft mismatch")
        for i, metric in enumerate(("control_us", "test_us")):
            dt = float(row[metric])
            require(0 < dt < 1e6, "invalid draft time")
            totals[w][i] += dt
        count += outputs
    require(seen == expected, "wrong draft test order")
    return {"outputs": count, "speed_factor": {k: a/b for k, (a, b) in totals.items()}}


def read(directory=HERE):
    micro = directory / "micro"
    with (micro / "draft-411.csv").open(newline="", encoding="utf8") as src:
        report = {"draft": draft(csv.DictReader(src))}
    for field, func in (("chain", chain), ("ordered", dense)):
        report[field] = func((micro / f"{field}.txt").read_text().splitlines())
    checks = [int(n) for n in re.findall(r"^D25 verified=(\d+)$",
              (directory / "proof25/events.txt").read_text(), re.MULTILINE)]
    require(checks and max(checks) >= 2**24, "draft verification counter missing")
    report["integrated_fp32_checks_at_least"] = max(checks)
    return report


if __name__ == "__main__":
    print(json.dumps(read(), indent=2, allow_nan=False))
