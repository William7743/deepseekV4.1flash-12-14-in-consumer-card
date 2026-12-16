"""Join local stream timings with completed GPU pool epochs. No prompt text is exported."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def collect(directory, label, build):
    events = defaultdict(list)
    for line in (
        (directory / "srv.log")
        .read_text(encoding="utf8", errors="replace")
        .splitlines()
    ):
        if not line.startswith("KVPOOL "):
            continue
        item = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        if "epoch" in item:
            events[item["epoch"]].append((line.split()[1], item))
    rows = []
    fields = set(
        "level pair mode heads epoch prompt_tokens cached_tokens completion_tokens input_sha256 output_sha256 timestamps_relative_s read_decode_bytes read_prompt_bytes draft_tokens accepted trigger counters".split()
    )
    with (directory / (label + ".jsonl")).open(encoding="utf8") as src:
        for line in src:
            data = json.loads(line)
            record = {k: v for k, v in data.items() if k in fields}
            if record["mode"] != "host":
                final = [
                    (kind, t)
                    for kind, t in events[record["epoch"]]
                    if kind in ("switch", "end")
                ]
                if len(final) != 1:
                    raise ValueError(
                        "Expected a completed, unique epoch. Finish the trial before exporting."
                    )
                kind, values = final[0]
                if values["mode"] != record["counters"]["mode"]:
                    raise ValueError("Changed GPU mode")
                record.update(telemetry=values, end_marker=kind)
            record["build"] = build
            rows.append(record)
    if not rows:
        raise ValueError("No measurements")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("label", help="Value of --label passed to session.py")
    parser.add_argument(
        "output", type=Path, help="New JSONL file. Stem becomes dataset label"
    )
    parser.add_argument(
        "--index", action="store_true", help="Normalize the initial 64-head pilot"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,49}", args.label):
        parser.error("Invalid trial label")
    rows = collect(args.run, args.label, args.output.stem)
    with args.output.open("x", encoding="utf8") as out:
        for row in rows:
            if args.index:
                row.pop("heads", None)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    print("Exported", len(rows), "observations including checks")


if __name__ == "__main__":
    main()
