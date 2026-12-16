"""Validate paired KV measurements and summarize each level and mode separately."""

import argparse
import json
import math
import re
import statistics
from collections import defaultdict


HASH = re.compile(r"[0-9a-f]{64}")
MODES = ("host", "dynamic")
INTEGER_FIELDS = {
    "level": None,
    "pair": 1,
    "prompt_tokens": 1,
    "cached_tokens": 0,
    "completion_tokens": 1,
    "read_decode_bytes": 0,
    "draft_tokens": 0,
    "accepted": 0,
}


def validate_row(row):
    """Raise ValueError for an invalid measurement."""
    if not isinstance(row, dict):
        raise ValueError("record must be an object")
    for field, minimum in INTEGER_FIELDS.items():
        value = row.get(field)
        if type(value) is not int or (minimum is not None and value < minimum):
            raise ValueError(f"invalid {field}")
    if row.get("mode") not in MODES:
        raise ValueError("invalid mode")
    for field in ("input_sha256", "output_sha256"):
        value = row.get(field)
        if not isinstance(value, str) or not HASH.fullmatch(value):
            raise ValueError(f"invalid {field}")
    times = row.get("timestamps_relative_s")
    if not isinstance(times, list) or not times:
        raise ValueError("timestamps_relative_s must be a nonempty list")
    if len(times) != row["completion_tokens"]:
        raise ValueError("Emitted events disagree with server usage")
    previous = 0
    for timestamp in times:
        if (
            type(timestamp) not in (int, float)
            or not math.isfinite(timestamp)
            or timestamp <= previous
        ):
            raise ValueError(
                "timestamps_relative_s must be finite, positive and increasing"
            )
        previous = timestamp
    if row["cached_tokens"] > row["prompt_tokens"]:
        raise ValueError("cached_tokens exceeds prompt_tokens")
    if row["accepted"] > row["draft_tokens"]:
        raise ValueError("accepted exceeds draft_tokens")


def _differences(host, dynamic):
    checks = {
        "input_sha256": host["input_sha256"] == dynamic["input_sha256"],
        "prompt_tokens": host["prompt_tokens"] == dynamic["prompt_tokens"],
        "completion_tokens": host["completion_tokens"] == dynamic["completion_tokens"],
        "timestamp_count": len(host["timestamps_relative_s"])
        == len(dynamic["timestamps_relative_s"]),
        "output_sha256": host["output_sha256"] == dynamic["output_sha256"],
        "cached_tokens": host["cached_tokens"] == dynamic["cached_tokens"],
        "draft_tokens": host["draft_tokens"] == dynamic["draft_tokens"],
        "accepted": host["accepted"] == dynamic["accepted"],
    }
    return [field for field, equal in checks.items() if not equal]


def _metrics(rows):
    itls, rates, gaps, ttfts = [], [], [], []
    for row in rows:
        times = row["timestamps_relative_s"]
        ttfts.append(times[0])
        if len(times) > 1:
            average = (times[-1] - times[0]) / (len(times) - 1)
            itls.append(average * 1000)
            rates.append(1 / average)
            gaps.extend(b - a for a, b in zip(times, times[1:]))
    gaps.sort()
    return {
        "requests": len(rows),
        "median_itl_ms": statistics.median(itls) if itls else None,
        "median_decode_tokens_s": statistics.median(rates) if rates else None,
        "p95_gap_ms": gaps[math.ceil(0.95 * len(gaps)) - 1] * 1000 if gaps else None,
        "median_ttft_s": statistics.median(ttfts) if ttfts else None,
        "read_decode_gb": sum(row["read_decode_bytes"] for row in rows) / 1e9,
    }


def summarize(rows):
    """Return pair diagnostics and metrics for all, matched and zero-read matched pairs.

    Invalid, duplicate or incomplete pairs raise ValueError. No pair is dropped
    silently. Decode rates use observed text-fragment intervals as token intervals.
    """
    pairs = defaultdict(dict)
    for index, row in enumerate(rows, 1):
        try:
            validate_row(row)
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        key = (row["level"], row["pair"])
        mode = row["mode"]
        if mode in pairs[key]:
            raise ValueError(f"duplicate {mode} for {key}")
        pairs[key][mode] = row

    diagnostics = []
    groups = defaultdict(lambda: {"all": [], "matched": [], "matched_zero_read": []})
    for (level, pair), modes in sorted(pairs.items()):
        if len(modes) != 2:
            raise ValueError(f"incomplete pair {(level, pair)}")
        differences = _differences(modes["host"], modes["dynamic"])
        zero_read = all(row["read_decode_bytes"] == 0 for row in modes.values())
        diagnostics.append(
            {
                "level": level,
                "pair": pair,
                "differences": differences,
                "matched": not differences,
                "zero_read": zero_read,
            }
        )
        for mode, row in modes.items():
            group = groups[(level, mode)]
            group["all"].append(row)
            if not differences:
                group["matched"].append(row)
                if zero_read:
                    group["matched_zero_read"].append(row)
    metrics = [
        {
            "level": level,
            "mode": mode,
            **{name: _metrics(values) for name, values in group.items()},
        }
        for (level, mode), group in sorted(groups.items())
    ]
    return {"pairs": diagnostics, "levels": metrics}


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: {exc.msg}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="input JSONL file")
    parser.add_argument("--json", action="store_true", help="print JSON results")
    args = parser.parse_args(argv)
    try:
        result = summarize(read_jsonl(args.path))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(f"Pairs: {len(result['pairs'])}")
    for pair in result["pairs"]:
        if pair["differences"]:
            print(
                f"Level {pair['level']} pair {pair['pair']}: differs in "
                + ", ".join(pair["differences"])
            )
    for level in result["levels"]:
        for subset in ("all", "matched", "matched_zero_read"):
            print(
                f"Level {level['level']} {level['mode']} {subset}: "
                + json.dumps(level[subset], allow_nan=False)
            )


if __name__ == "__main__":
    main()
