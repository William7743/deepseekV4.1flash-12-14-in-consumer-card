"""Extract audited allocation counters and receipt labels only."""

from pathlib import Path
import re
import sys
import csv
import json

if len(sys.argv) != 2:
    raise SystemExit("supply the private run directory")
src = Path(sys.argv[1])
names = "class revision rows active_bytes capacity_bytes scored refreshed experts tiles interior_pages duplicate_pages tiled_pages failed free_bytes ms".split()
rows = []
for line in (src / "server.log").read_text(errors="replace").splitlines():
    if "E20 tier " not in line:
        continue
    z = line.split("E20 tier ", 1)[1].split()
    if [s.partition("=")[0] for s in z] != names:
        raise ValueError("unexpected counter list")
    fields = [s.partition("=")[2] for s in z]
    if not all(re.fullmatch("[0-9]+", s) for s in fields[:-1]) or not re.fullmatch(
        "[0-9]+[.][0-9]+", fields[-1]
    ):
        raise ValueError("non-numeric counters")
    if int(fields[names.index("failed")]):
        raise ValueError("one or more residency checks failed")
    rows.append(fields)
labels = []
for phase in ("learn", "exposure", "familiar"):
    p = src / (phase + ".jsonl")
    if p.exists():
        for r in map(json.loads, p.read_text().splitlines()):
            if not re.fullmatch(r"L|C|[dh](?:0[1-9]|1[0-2])", r["workload"]) or any(
                type(r[k]) is not int or r[k] < 0 for k in ("trial", "index")
            ):
                raise ValueError("invalid receipt label")
            labels.append([phase, r["trial"], r["workload"], r["index"]])
if not rows or len(rows) != len(labels):
    raise ValueError("unexpected scan count")


def emit(out):
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["phase", "trial", "workload", "index"] + names)
    for r, label in zip(rows, labels):
        if int(r[0]) != (label[2] != "L"):
            raise ValueError("class mismatch")
        w.writerow(label + r)


emit(sys.stdout)
