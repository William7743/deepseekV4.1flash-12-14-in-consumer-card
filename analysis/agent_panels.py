"""Check matrix comparisons and derive only like-for-like panel timings."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
from agent_tools import check, compare, rows
from agent_kernels import check as replay
from agent_prefill import BASE as PREFILL, account

BASE = PREFILL.parent/"panels"
FILES = {"amx": (34, 28760576), "gpu": (62, 75739648), "host8": (66, 132760576),
         "wide8": (138, 405720608), "transfer": (72, 460459680),
         **{f"sweep{n}": (58, 71136768) for n in (1, 2, 4)}}


def matrices(path, label):
    with path.open() as f:
        raw = list(csv.DictReader(f))
    total = 0
    records, seen = [], set()
    for row in raw:
        numeric = {k: float(v) if k.endswith("_ms") or k == "max_error" else int(v)
                   for k, v in row.items()}
        key = tuple((k, v) for k, v in numeric.items()
                    if not k.endswith("_ms") and k not in ("floats", "differences", "max_error", "resident"))
        if (key in seen or numeric["differences"] != 0 or numeric["max_error"] != 0
                or any(not math.isfinite(v) or v < 0 or (k.endswith("_ms") and v == 0)
                       for k, v in numeric.items())):
            raise ValueError(f"{label} duplicate or failed comparison")
        seen.add(key)
        if "experts" in numeric:
            n = numeric["outputs"]*numeric["experts"]*numeric["positions"]
            if numeric["width"]*numeric["outputs"] != 5120*2304:
                raise ValueError("expert shape")
            if label.startswith("sweep") and numeric["groups"] != int(label[-1]):
                raise ValueError("wrong panel size")
        else:
            n = numeric.get("gpu", numeric["rows"])*numeric["groups"]*numeric["tokens"]
            if "gpu" in numeric and not (0 < numeric["gpu"] <= numeric["stored"] <= numeric["rows"]):
                raise ValueError("device prefix")
        if n <= 0 or (label != "host8" and n != numeric["floats"]):
            raise ValueError("wrong element count")
        total += n
        records.append(numeric)
    if (len(records), total) != FILES[label]:
        raise ValueError(f"incomplete {label} sweep")
    return records


def transfers(records):
    by_shape = defaultdict(list)
    for r in records:
        by_shape[(r["width"], r["tokens"])].append(r)
    if set(by_shape) != {(w, t) for w in (1280, 4096, 8192) for t in (65, 130, 512, 2048)}:
        raise ValueError("transfer shapes")
    result = {}
    for key, group in by_shape.items():
        if ([r["repeat"] for r in group] != list(range(6))
                or [r["original"] for r in group] != [0, 1, 1, 0, 0, 1]
                or [r["resident"] for r in group] != [0, 1, 1, 1, 1, 1]
                or any(r["mode"] != 1 for r in group)
                or len({(r["rows"], r["gpu"], r["groups"], r["stored"]) for r in group}) != 1):
            raise ValueError("expected warmups followed by ABBA")
        result["x".join(map(str, key))] = [
            median(group[i]["gpu_ms"] for i in pair) for pair in ((2, 5), (3, 4))]
    return result


def grouped(records):
    result = {}
    for low, high in ((8, 16), (17, 64), (65, 2048)):
        ratios = [r["one_ms"]/r["many_ms"] for r in records if low <= r["positions"] <= high]
        result[f"{low}-{high}"] = dict(n=len(ratios), faster=sum(x > 1 for x in ratios),
                                       median_ratio=median(ratios))
    return result


def diagnostic(path, amx):
    c = json.loads((path/"counters.json").read_text())
    w = c.pop("wide8")
    if (set(w) != {"calls", "elements", "deferred"} or any(type(v) is not int for v in w.values())
            or w["deferred"] != 0 or not 0 < w["calls"] <= c["host8"]["calls"]
            or not w["calls"] <= w["elements"] <= c["host8"]["elements"]):
        raise ValueError("invalid GPU prefix counter")
    if amx:
        host = c.pop("host8")
        if not 0 < host["calls"] <= host["elements"]:
            raise ValueError("invalid host8 counter")
        group, a = account(c, "amx")
    else:
        account(c, "host8")
        group, a, host = 0, 0, c["host8"]
    return dict(verified_group_rows=group, amx_min=a, dense_min=host["elements"],
                prefix_min=w["elements"])


def report(base=BASE):
    runs = {k: matrices(base/(k+".csv"), k) for k in FILES}
    first = base/"gtest51"
    second = base/"abcheck57x512"
    third = base/"verify60"
    ref = replay(rows(PREFILL/"host8/first2048.jsonl"), 2048, "first", [0])[0]
    for run in (first, third):
        compare(rows(PREFILL/"host8/tools4.jsonl"), rows(run/"tools4.jsonl"))
        current = replay(rows(run/"first2048.jsonl"), 2048, "first", [0])[0]
        if any(ref[key] != current[key] for key in ("payload_sha256", "text_sha256")):
            raise ValueError("changed replay")
    for i, seed in enumerate((219, 113), start=1):
        run = rows(second/f"run0{i}.jsonl")
        if (not check(run)["valid"] or len(run) != 3 or run[0]["rows"] != 86
                or run[0]["seed"] != seed):
            raise ValueError("invalid tool run")
    return dict(elements={k: v[1] for k, v in FILES.items()}, grouped=grouped(runs["sweep4"]),
                transfer_ms=transfers(runs["transfer"]),
                diagnostics=[diagnostic(first, False), diagnostic(second, True), diagnostic(third, True)])


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
