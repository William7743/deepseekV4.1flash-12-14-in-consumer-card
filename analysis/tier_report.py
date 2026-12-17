"""Report offline tier measurements for first-use profiles."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from continuation_pairs import MATCH_FIELDS, metrics, read_jsonl, validate_row
from first_use import summarize, validate_phase

DATA = Path(__file__).resolve().parents[1] / "measurements" / "first-use"
CODES = ["d01", "d05", "d09"]
COUNTS = (
    "trial",
    "index",
    "class",
    "revision",
    "rows",
    "active_bytes",
    "capacity_bytes",
    "scored",
    "refreshed",
    "experts",
    "tiles",
    "interior_pages",
    "duplicate_pages",
    "tiled_pages",
    "failed",
    "free_bytes",
)
FIELDS = {"phase", "workload", "ms", *COUNTS}


def read_tiers(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != FIELDS:
            raise ValueError("invalid tier columns")
        result = []
        for line in reader:
            row = dict(line)
            for key in COUNTS:
                row[key] = int(row[key])
                if row[key] < 0:
                    raise ValueError(f"negative {key}")
            row["ms"] = float(row["ms"])
            if not math.isfinite(row["ms"]) or row["ms"] < 0:
                raise ValueError("invalid scan duration")
            if row["active_bytes"] != row["rows"] * 256:
                raise ValueError("active bytes differ from rows * 256")
            if row["active_bytes"] > row["capacity_bytes"]:
                raise ValueError("active bytes exceed capacity")
            if (
                not row["tiled_pages"]
                <= row["duplicate_pages"]
                <= row["interior_pages"]
            ):
                raise ValueError("invalid page counts")
            if row["failed"]:
                raise ValueError("failed page scan")
            result.append(row)
    return result


def rate(row):
    value = metrics([row])["median_decode_tokens_s"]
    if value is None:
        raise ValueError("missing decode rate")
    return value


def load_profile(directory):
    learn = list(read_jsonl(directory / "learn.jsonl"))
    exposure = list(read_jsonl(directory / "exposure.jsonl"))
    expected = [(i, "L", j) for i in range(3) for j in (1, 2)]

    def key(r):
        return r["trial"], r["workload"], r["index"]

    if [key(r) for r in learn] != expected:
        raise ValueError("invalid primer order")
    for r in learn:
        validate_row(r)
    validate_phase(exposure, CODES)
    if len({r["mode"] for r in learn + exposure}) != 1:
        raise ValueError("inconsistent mode")
    if learn[-1]["epoch"] >= exposure[0]["epoch"]:
        raise ValueError("invalid primer epoch order")
    for r in learn:
        ref = next(x for x in learn if x["index"] == r["index"])
        if any(r[f] != ref[f] for f in MATCH_FIELDS):
            raise ValueError("primer output mismatch")
    tiers = read_tiers(directory / "tiers.csv")
    receipts = [("learn", r) for r in learn] + [("exposure", r) for r in exposure]
    if len(tiers) != len(receipts):
        raise ValueError("tier receipt count mismatch")
    for tier, (phase, r) in zip(tiers, receipts):
        if (tier["phase"], *key(tier)) != (phase, *key(r)):
            raise ValueError("tier receipt order mismatch")
        if tier["class"] != int(r["workload"] != "L"):
            raise ValueError("tier class mismatch")
    return learn, exposure, tiers


def memory(row):
    # Interior pages exclude shared boundary pages. Host pages are 4096 bytes.
    return dict(
        used_mib=row["active_bytes"] / 2**20,
        allocated_mib=row["capacity_bytes"] / 2**20,
        interior_gib=row["interior_pages"] * 4096 / 2**30,
        duplicate_gib=row["duplicate_pages"] * 4096 / 2**30,
        tiled_gib=row["tiled_pages"] * 4096 / 2**30,
    )


def report_profile(learn, exposure, tiers):
    codes = [r for r in exposure if r["workload"] != "L"]
    longs = [r for r in exposure if r["workload"] == "L"]
    # Tier rows are aligned to receipts, so the final primer and first code
    # and final long are direct positions in the combined sequence.
    return dict(
        cold_d01_tokens_s=rate(codes[0]),
        median_code_tokens_s=median(map(rate, codes)),
        median_long_tokens_s_by_index={
            str(i): median(rate(r) for r in longs if r["index"] == i) for i in (1, 2)
        },
        first_primer_end=memory(tiers[1]),
        last_pre_code=memory(tiers[len(learn) - 1]),
        first_code=memory(tiers[len(learn)]),
        final_long=memory(tiers[-1]),
        median_scan_ms=median(r["ms"] for r in tiers),
    )


def analyze(names, base=DATA):
    profiles = {}
    loaded = []
    for name in names:
        if name in profiles:
            raise ValueError("duplicate profile")
        if Path(name).name != name or name in (".", "..", ""):
            raise ValueError("invalid profile name")
        learn, exposure, tiers = load_profile(base / name)
        profiles[name] = report_profile(learn, exposure, tiers)
        loaded.append((learn, exposure))
    if not loaded:
        raise ValueError("no profiles")
    diagnostics = []
    for name, (learn, exposure) in zip(names, loaded):
        comparison = summarize(loaded[0][1], exposure, CODES)
        if not comparison["comparable"]:
            diagnostics.append(
                dict(profile=name, differences=comparison["diagnostics"])
            )
        for a, b in zip(loaded[0][0], learn):
            fields = [f for f in MATCH_FIELDS if a[f] != b[f]]
            if fields:
                diagnostics.append(
                    dict(profile=name, primer_trial=b["trial"], differences=fields)
                )
    return dict(comparable=not diagnostics, diagnostics=diagnostics, profiles=profiles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profiles", nargs="*", default=["tier-gpu", "tier-cpu", "tier-distinct"]
    )
    args = parser.parse_args(argv)
    try:
        result = analyze(args.profiles)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(json.dumps(dict(comparable=False, error=str(exc))))
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
