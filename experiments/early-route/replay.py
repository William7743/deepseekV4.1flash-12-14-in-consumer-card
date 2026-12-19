"""Offline study. Run from the public repository or pass its path as argument."""
import csv
import gzip
import hashlib
import heapq
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SOURCE = "742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c"
LAYERS, EXPERTS = 40, 384


def require(test, message):
    if not test:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return [{k: int(v) if v.isdigit() else v for k, v in row.items()}
                for row in csv.DictReader(src)]


def counters(root):
    """The first R25 counters in each period describe the first coding turn."""
    rows = []
    for i in range(1, 5):
        d = root / "pass-cost" / f"p{i}xnew"
        requests = list(map(json.loads, (d / "exposure.jsonl").read_text().splitlines()))
        turn, a, b = requests[:3]
        require([r["workload"] for r in (turn, a, b)] == [f"p{i:02}", "L", "L"]
                and turn["cached_tokens"] == 0 and turn["completion_tokens"] == 128
                and all(r["prompt_tokens"] == 132227 for r in (a, b)), "turn order")
        log = (d / "events.txt").read_text()
        def first(label):
            line = next(x for x in log.splitlines() if x.startswith(label))
            return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        r, ring, pool = first("R25 checked"), first("E20 ring"), first("S51 frames")
        aio = first("S52 posted")
        require(aio["posted"] == aio["done"] and not aio["errors"] and not aio["refused"]
                and 0 < aio["batches"] <= aio["done"], "AIO counter mismatch")
        require(r["decode"] + r["prefill"] == ring["reads"] and ring["failed"] == 0
                and r["cross"] <= min(r["reread"], r["decode"])
                and pool["frames"] == 1104, "ring accounting")
        intervals = len(turn["content_ns"]) - 1
        passes = intervals - turn["accepted"]
        measured_ms = (turn["content_ns"][-1] - turn["content_ns"][0]) / 1e6
        require(intervals == 127 and passes > 0 and measured_ms > 0, "post-first interval")
        target_ms = 1000 * intervals / 31
        rows.append(dict(case=turn["workload"], process_bytes=turn["decode_bytes"],
                         long_1_bytes=a["decode_bytes"], long_2_bytes=b["decode_bytes"],
                         direct_path_reads=r["decode"], prior_read_and_prefill=r["cross"],
                         aio_done=aio["done"], aio_harvests=aio["batches"],
                         passes=passes, actual_ms_per_pass=round(measured_ms / passes, 3),
                         target_ms_per_pass=round(target_ms / passes, 3),
                         required_reduction_ms_per_pass=round((measured_ms-target_ms) / passes, 3)))
    return rows


def layer_spans(root):
    """Report overlapping clocks separately. Their difference is not SSD latency."""
    spans = read_csv(root / "routed-flow/micro/spans37.csv")
    require(len(spans) == 4600 and all(x["layer"] == i % LAYERS and
            0 <= max(x["host_us"], x["gpu_us"]) <= x["elapsed_us"] and
            0 <= x["reads"] <= 108 for i, x in enumerate(spans)), "span layout")
    for i in range(0, len(spans), LAYERS):
        require(len({x["width"] for x in spans[i:i + LAYERS]}) == 1, "pass width")
    sample = [x for x in spans if x["width"] == 5]
    require(len(sample) == 4360, "width-five panel")
    rows = []
    for lo, hi in ((0, 0), (1, 3), (4, 108)):
        group = [x for x in sample if lo <= x["reads"] <= hi]
        deltas = [x["host_us"] - x["gpu_us"] for x in group]
        rows.append(dict(min_reads=lo, max_reads=hi, visits=len(group),
                         host_later=sum(v > 0 for v in deltas),
                         median_host_minus_device_us=median(deltas),
                         sum_positive_difference_us=sum(max(0, v) for v in deltas),
                         reads=sum(x["reads"] for x in group)))
    return rows


def independent_work(root):
    """Historical operator costs in seven runs of the same warm Y prompt."""
    from tensor_trace import graphs
    rows = []
    paths = sorted((root / "tensor/operator-traces").glob("*.txt.gz"))
    require(len(paths) == 7, "expected seven old profiles")
    for path in paths:
        count = 0
        with gzip.open(path, "rt", encoding="utf8") as src:
            for size, ops in graphs(src):
                if size != 4993:
                    continue
                count += 1
                mix = [i for i, op in enumerate(ops) if ".hc_ffn_fn.weight" in op[1]]
                require(len(mix) == LAYERS and all(i > 0 and ops[i][0] == "MUL_MAT"
                        and ops[i][1] == f"blk.{layer}.hc_ffn_fn.weight"
                        and ops[i-1][0] == "RMS_NORM" for layer, i in enumerate(mix)),
                        "cannot identify adjacent norm and mix")
                projection = sum(ops[i][3] for i in mix)
                norm = sum(ops[i-1][3] for i in mix)
                rows.append(dict(profile=path.name.split(".")[0], step=count,
                                 mix_us=projection, adjacent_norm_us=norm,
                                 combined_us=projection+norm))
        require(count == 13, "expected thirteen verification steps")
    return rows


def prior(root):
    path = root / "first-use/micro/prior.csv"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(digest == "4873bf0382ac4ec64d359940c7e0ebc1e0a703af0f8a2ef208a5a6a454a586e2", "prior")
    rows = read_csv(path)
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["coverage"],
                   -rows[i]["forwards"], -rows[i]["assignments"], i))
    require(len(rows) == LAYERS * EXPERTS and all(x["layer"] * EXPERTS + x["expert"] == i
            for i, x in enumerate(rows)), "prior layout")
    return order


def inputs(root):
    from expert_predict import load_routes
    # The repository loader validates every frame before deduplication.
    dec = load_routes(root.parent)
    with gzip.open(root / "tensor/interval-routes.json.gz", "rt", encoding="utf8") as f:
        frames = json.load(f)
    pre = {}
    n = 0
    for frame in frames[:3]:
        for layer, selected in enumerate(frame):
            for pos, e in enumerate(selected):
                key = layer * EXPERTS + e
                pre[key] = (n + pos // 6, pre.get(key, (0, 0))[1] + 1)
        n += len(frame[0]) // 6
    require(n == 55, "unknown prefill boundary")
    for name, batches in dec.items():
        stream = [[tuple(layer * EXPERTS + e for e in sorted(row))
                   for layer, row in enumerate(frame)] for frame in batches]
        yield name, stream, ({key: (n - last, hits) for key, (last, hits) in pre.items()}
                             if name == "interval" else {})


class Pool:
    """Scores affect admission and retention only. All requested misses are serviced."""
    def __init__(self, limit, policy, pre):
        self.limit, self.policy, self.pre = limit, policy, pre
        self.times, self.hits, self.loads = {}, Counter(), Counter()
        self.clock = 0
        self.pressure = [0] * LAYERS

    def score(self, key):
        # Prefill signal, hit and reread bonuses mirror S51 at triplet granularity.
        age, count = self.pre.get(key, (999, 0))
        bonus = (40 * (age <= 16) + 60 * (count >= 2) + 45 * (age <= 4)
                 + 30 * (self.hits[key] > 0) + 24 * (self.loads[key] >= 2))
        if self.policy == "lru":
            bonus = 0
        if self.policy == "busy":
            bonus += 25 * self.pressure[key // EXPERTS]
        return self.times[key] * 100 + self.limit * bonus

    def seed(self, order="recent"):
        # One completed layer at a time. One candidate per distinct triplet.
        # Its final position and frequency within the prompt are available
        # when that layer's route table is complete. Never reload a loser.
        if order == "arrival":
            for key in sorted(self.pre):
                self.clock += 1
                self.loads[key] += 1
                if len(self.times) == self.limit:
                    victim = min(self.times, key=self.score)
                    del self.times[victim]
                self.times[key] = self.clock
            return
        held = []
        for key in sorted(self.pre):
            age, count = self.pre[key]
            # Hashing breaks ties without favoring early or late layers.
            tie = (key * 2654435761) & 0xffffffff
            score = (-age, count, tie)
            if order == "repeat":
                score = (int(count > 1), -age, count, tie)
            self.loads[key] += 1
            item = score, key
            if len(held) < self.limit:
                heapq.heappush(held, item)
            else:
                heapq.heappushpop(held, item)
        for _, key in sorted(held):
            self.clock += 1
            self.times[key] = self.clock

    def access(self, keys, layer, step):
        require(len(set(keys)) == len(keys) and all(k // EXPERTS == layer for k in keys),
                "unmerged or wrong layer")
        # Resolve all hits before allocating. A single layer may use transient
        # scratch beyond its quota, and releases it before the next layer.
        misses = [k for k in keys if k not in self.times]
        for key in keys:
            if key in self.times:
                self.hits[key] += 1
            else:
                self.loads[key] += 1
            self.clock += 1
            self.times[key] = self.clock
        # One missing triplet is three projections. Once two or more miss,
        # keep recent weights from this layer a little longer. Use only
        # observed routes. Decay automatically on the next quieter pass.
        if self.policy == "busy":
            value = self.pressure[layer] + (1 if len(misses) >= 2 else -1)
            self.pressure[layer] = max(0, min(4, value))
        remove = len(self.times) - self.limit
        if remove > 0:
            def rank(k):
                v = self.score(k)
                if self.policy == "turn" and step == 0 and k // EXPERTS > layer:
                    v += self.limit * 100
                return v, k
            for key in heapq.nsmallest(remove, self.times, key=rank):
                del self.times[key]
        return len(misses)


def replay(stream, pre, policy="lru", warm=True, separate=False, cap=368, offset=0,
           order="recent"):
    require(cap > 0 and policy in ("lru", "tail", "turn", "busy"), "policy")
    require(order in ("recent", "repeat", "arrival"), "seed order")
    pools = []
    if separate:
        for layer in range(LAYERS):
            lim = cap // LAYERS + int((layer - offset) % LAYERS < cap % LAYERS)
            pools.append(Pool(lim, policy, {k: v for k, v in pre.items() if k // EXPERTS == layer}))
    else:
        pools.append(Pool(cap, policy, pre))
    if warm:
        for p in pools:
            if p.limit:
                p.seed(order)
    seeded = sum(len(p.times) for p in pools)
    stats = []
    for step, frame in enumerate(stream):
        require(len(frame) == LAYERS, "missing layer")
        stats.append([(pools[i] if separate else pools[0]).access(row, i, step)
                      for i, row in enumerate(frame)])
    require(sum(p.limit for p in pools) == cap and all(len(p.times) <= p.limit for p in pools),
            "cache limit")
    total = sum(sum(map(len, frame)) for frame in stream)
    return dict(seeded=seeded, uses=total, first=sum(stats[0]), first_5=sum(map(sum, stats[:5])),
                misses=sum(map(sum, stats)), sum_worst=sum(map(max, stats)),
                layers_ge_2=sum(n >= 2 for frame in stats for n in frame),
                layers_ge_3=sum(n >= 3 for frame in stats for n in frame))


def compare(root):
    order = prior(root)
    rows = []
    for name, stream, pre in inputs(root):
        for cutoff in (6550, 8200, 9580, 10000):
            fixed = set(order[:cutoff])
            tail = {k: v for k, v in pre.items() if k not in fixed}
            trace = [[tuple(k for k in r if k not in fixed) for r in f] for f in stream]
            for mode in ("split", "shared", "seeded", "tail", "turn", "arrival", "repeat", "busy"):
                if not pre and mode not in ("split", "shared", "tail", "busy"):
                    continue
                policy = {"turn": "turn", "tail": "tail", "arrival": "tail",
                          "repeat": "tail", "busy": "busy"}.get(mode, "lru")
                results = [replay(trace, tail, policy, mode not in ("split", "shared"),
                                  mode == "split", offset=o,
                                  order="arrival" if mode == "busy" else
                                  mode if mode in ("arrival", "repeat") else "recent")
                           for o in (range(0, LAYERS, 8) if mode == "split" else [0])]
                vals = {k: sum(r[k] for r in results) / len(results) for k in results[0]}
                rows.append(dict(case=name, resident=cutoff, policy=mode, passes=len(stream), **vals))
    return rows


def main(repo):
    sys.path.insert(0, str(repo / "analysis"))
    data = repo / "measurements"
    for name, rows in (("counters", counters(data)), ("layers", layer_spans(data)),
                       ("work", independent_work(data)),
                       ("replay", compare(data))):
        with (HERE / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
