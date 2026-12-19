"""Independently verify exported CPU observations against archived controls."""
import csv
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(root):
    ref = table(root / "measurements/pass-cost/states/streams.csv")
    def key(row, name):
        return (row["seed"], row["alphabet"], row[name], row["arm"])
    lookup = {key(r, "length"): r for r in ref if r["arm"] in ("greedy", "follow5")}
    check(len(lookup) == 96, "reference shape")
    actual = table(HERE / "graph_pairs.csv")
    expected = {(k, "1024") for k in lookup} | {
        (k, "2048") for k in lookup if k[:2] == ("1407", "4")}
    check(len(actual) == len(expected) == 108, "incomplete observations")
    seen = set()
    for row in actual:
        k = key(row, "input")
        seen.add((k, row["context"]))
        check(row["active"] == str(int(row["context"] == "1024")), "path marker")
        for field, refkey in [("tokens", "output_tokens"), ("ids_sha256", "token_sha256"),
                              ("text_sha256", "text_sha256"), ("draft", "generated_draft"),
                              ("accepted", "accepted_draft")]:
            check(row[field] == lookup[k][refkey], f"{k} {field}")
    check(seen == expected, "missing pair")
    order = table(HERE / "graph_order.csv")
    sigs = set()
    for raw in order:
        r = {k: int(v) for k, v in raw.items()}
        k = (r["context"], r["requested"], r["active"])
        sigs.add(k)
        a = min(r["post"], r["comb"])
        b = max(r["post"], r["comb"])
        if r["active"]:
            check(0 <= r["topk"] < r["mix"] < a <= b < r["first_expert"], "early order")
        else:
            check(0 <= r["mix"] < a <= b < r["topk"] < r["first_expert"], "control order")
    check(sigs == {(1024, 0, 0), (1024, 1, 1), (2048, 1, 0)}, "incomplete guards")
    print("Verified", len(actual), "pairs and", len(order), "distinct graph signatures.")
    print("Pairs by context and sampling", dict(Counter((r["context"], r["arm"]) for r in actual)))
    print("Recorded active widths", sorted({r["width"] for r in order if r["active"] == "1"}))


if __name__ == "__main__":
    validate(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
