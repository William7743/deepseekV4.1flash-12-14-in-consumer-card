"""Check the fixed calibration set, then write its aggregate table as C++."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "measurements" / "first-use"
CALIBRATION = ("d02", "d03", "d04", "d06", "d07", "d08", "d10", "d11", "d12")
SIGNATURE = "4873bf0382ac4ec64d359940c7e0ebc1e0a703af0f8a2ef208a5a6a454a586e2"
COLUMNS = "layer,expert,forwards,assignments,coverage,decode_only,prefill,tiled".split(
    ","
)


def calibration_steps(three=False):
    frames = {}
    for name in ("meter",) if three else ("meter", "calibration"):
        for path in (BASE / name).glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                key = r["workload"]
                if key in {"C", "L"}:
                    continue
                n = r["completion_tokens"] - 1 - r["accepted"]
                row = (n, r["payload_sha256"], r["text_sha256"])
                if n <= 0 or frames.setdefault(key, row) != row:
                    raise ValueError("inconsistent calibration records")
    if set(frames) != ({"d02", "d06", "d10"} if three else set(CALIBRATION)):
        raise ValueError("calibration cases changed")
    return sum(n for n, *_ in frames.values())


def generate(three=False):
    path = BASE / "micro" / ("prior-three.csv" if three else "prior.csv")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    expected = (
        "77caddfd78f4dd677e3f3e001ad899a4db69376ef23bb0602f2a084206d92de3"
        if three
        else SIGNATURE
    )
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unexpected prior table")
    n = calibration_steps(three)
    if n != (120 if three else 332):
        raise ValueError("unexpected verification count")
    rows = list(csv.reader(data.decode("ascii").splitlines()))
    if len(rows) != 1 + 40 * 384 or rows[0] != COLUMNS:
        raise ValueError("unexpected table layout")
    lines = [
        "#pragma once",
        "struct E20Heat {unsigned short hits,positions,coverage,newer,prefill,tiled;};",
        f"static constexpr int e20_frames={n};",
        "static constexpr E20Heat e20_prior[40*384]={",
    ]
    for i, values in enumerate(rows[1:]):
        layer, expert, hits, pos, coverage, fresh, pre, tiled = map(int, values)
        if (
            (layer, expert) != divmod(i, 384)
            or not 0 <= hits <= n
            or not hits <= pos <= hits * 6
            or not 0 <= fresh <= coverage <= min(hits, 3 if three else 9)
            or not 0 <= tiled <= pre <= (3 if three else 9)
        ):
            raise ValueError(f"invalid calibration row {i}")
        lines.append(" {" + ",".join(values[2:]) + "},")
    lines.append("};")
    return ("\n".join(lines) + "\n").encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument(
        "--three",
        action="store_true",
        help="Reconstruct the earlier overlap diagnostic",
    )
    args = parser.parse_args()
    path = args.header
    result = generate(args.three)
    with path.open("xb") as target:
        target.write(result)
    print(hashlib.sha256(result).hexdigest(), path)
