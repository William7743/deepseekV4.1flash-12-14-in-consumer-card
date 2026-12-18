"""Recompute the engineering probes. Do not pool these with the blind questions."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from routed_flow import DATA, MATCH, metrics, require


def read_csv(path):
    with path.open(encoding="utf8", newline="") as inp:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(inp)]


def probes(data=DATA):
    micro = data / "micro"
    traces = read_csv(micro / "spans37.csv")
    layer = [r for r in traces if r["width"] == 5]
    require(len(layer) == 4360, "unexpected verification width distribution")
    fields = ("host_us", "gpu_us", "elapsed_us", "quant_us")
    bins = {}
    for key, low, high in (("mapped", 0, 0), ("1-3 reads", 1, 3), ("more", 4, 108)):
        selected = [r for r in layer if low <= r["reads"] <= high]
        bins[key] = dict(samples=len(selected), **{
            k: median(r[k] for r in selected) for k in fields})
    operators = read_csv(micro / "operators43.csv")
    require(all(sum(r[k] for k in ("routed_us", "dense_us", "attn_us", "other_us"))
                == r["duration_us"] for r in operators), "invalid operation total")
    breakdown = {}
    for n in (4993, 416, 25):
        selected = [r for r in operators if r["nodes"] == n]
        breakdown[str(n)] = dict(graphs=len(selected), **{
            k[:-3] + '_ms': mean(r[k] for r in selected) / 1000
            for k in selected[0] if k.endswith("_us")})
    enc = read_csv(micro / "check44.csv")
    require(len(enc) == 32 and all(r["blocks_checked"] == 65536 for r in enc),
            "invalid Q8_K check")
    speed = {}
    for n in (2304, 5120):
        a, b = [median(r["ns_per_row"] for r in enc
                       if r["elements"] == n and r["variant"] == mode)
                for mode in (0, 1)]
        speed[n] = dict(original_ns=a, vector_ns=b, speedup=a / b)
    io = read_csv(micro / "shards46.csv")
    require(len(io) == 192, "missing direct-read trials")
    splits = {n: [median(r["elapsed_us"] for r in io
                         if r["groups"] == n and r["parts"] == p)
                  for p in (1, 2, 3, 4)] for n in (1, 2, 3)}
    return dict(layer_median_us=bins, graph_means_ms=breakdown,
                q8_pack=speed, direct_read_medians_us=splits)


def development(data=DATA):
    def code(run):
        rows = [json.loads(s) for s in (data / run / "exposure.jsonl").read_text().splitlines()]
        return [r for r in rows if r["workload"] != "L"]

    table = {}
    for run in ("four38a", "price38a", "park40a", "delay40a", "lift41a",
                "wide41a", "swzero41a", "copy42a", "input42a", "pack44a",
                "merge47a", "five48a", "basecap48a", "rs49a"):
        rows = code(run)
        reference = code("four38a")
        require(len(rows) == (2 if run in ("copy42a", "input42a") else 3),
                "incomplete development run")
        stats = []
        for a, b in zip(reference, rows):
            require(all(a[k] == b[k] for k in MATCH if k != "text_sha256"),
                    "unexpected work or token count")
            stats.append(dict(case=b["workload"], same_text=b["text_sha256"] == a["text_sha256"],
                              draft=b["draft_tokens"], accepted=b["accepted"], **metrics([b])))
        table[run] = stats
    return table


if __name__ == "__main__":
    print(json.dumps(dict(probes=probes(), development=development()), indent=2))
