"""Check the opt-in graph on synthetic CPU fixtures. No model download or GPU."""
import argparse
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ORDER = re.compile(r"EARLY67 early=(\d+) tokens=(\d+) route=(-?\d+) mix=(-?\d+) post=(-?\d+) comb=(-?\d+) use=(-?\d+)")


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


class LocalServer:
    """Supply switches only to the short-lived loopback fixture process."""
    def __init__(self, early, context):
        self.early, self.context = early, context

    def __getattr__(self, key):
        return getattr(subprocess, key)

    def Popen(self, args, **kw):
        args = list(args)
        args[args.index("--ctx-size") + 1] = str(self.context)
        kw["env"].update(S4_TOY_EARLY_ROUTE=str(int(self.early)), S4_TOY_ROUTE_AUDIT="1")
        return subprocess.Popen(args, **kw)


def order_check(text, enabled):
    samples = set(tuple(map(int, row)) for row in ORDER.findall(text))
    require(samples, "no graph-order audit")
    for early, width, route, mix, post, comb, use in samples:
        require(early == enabled and 1 <= width <= 6, "wrong path")
        require(min(route, mix, post, comb, use) >= 0, "missing op " + str((route, mix, post, comb, use)))
        if enabled:
            require(route < mix < min(post, comb) <= max(post, comb) < use, "route not earlier")
        else:
            require(mix < min(post, comb) <= max(post, comb) < route < use, "baseline order")
    return samples


def run(repo, code, exe, smoke=False):
    fixtures = repo / "experiments/pass-cost"
    sys.path[:0] = [str(fixtures), str(code / "gguf-py")]
    from make_fixture import generate
    script = importlib.util.spec_from_file_location("stream_tests", fixtures / "check-streams.py")
    tests = importlib.util.module_from_spec(script)
    script.loader.exec_module(tests)
    with (repo / "measurements/pass-cost/states/streams.csv").open(newline="") as f:
        reference = {tuple(r[:4]): tuple(r[4:]) for r in list(csv.reader(f))[1:]}
    require(len(reference) == 384, "published control table")
    comparisons = []
    orders = set()
    seeds = tests.SEEDS[:1] if smoke else tests.SEEDS
    alphabets = [4] if smoke else [4, 8]
    lengths = tests.LENGTHS[:1] if smoke else tests.LENGTHS
    with tempfile.TemporaryDirectory(prefix="early67-") as tmp:
        for seed in seeds:
            for alphabet in alphabets:
                stem = str(seed) + "-" + str(alphabet)
                target = Path(tmp) / (stem + "-t.gguf")
                draft = Path(tmp) / (stem + "-d.gguf")
                generate(target, kind="target", seed=seed, alphabet=alphabet, shared_tail=True)
                generate(draft, kind="draft", seed=seed, alphabet=alphabet)
                for arm in ("greedy", "follow5"):
                    trim, depth, layout, lazy = tests.VARIANTS.get(arm, (0, 4, 0, 0))
                    controls = {}
                    configs = [(1024, False), (1024, True)]
                    if seed == seeds[0] and alphabet == 4:
                        configs.append((2048, True))
                    for context, enabled in configs:
                        filename = stem + "-" + arm + "-" + str(context) + str(enabled) + ".log"
                        log = Path(tmp) / filename
                        tests.subprocess = LocalServer(enabled, context)
                        with tests.server(exe, target, None if arm == "greedy" else draft, log,
                                          trim, depth, layout=layout, lazy=lazy,
                                          follow=int(arm.startswith("follow"))) as port:
                            for n in lengths:
                                row = tests.tagged(port, seed, n, 96, log, arm)
                                actual = tuple(map(str, row[2:]))
                                ref = reference[str(seed), str(alphabet), str(n), arm]
                                if not enabled:
                                    controls[n] = actual
                                    continue
                                require(actual == controls[n], f"{stem} {arm} {n} control mismatch")
                                require(actual == ref, f"{stem} {arm} {n} reference mismatch")
                                comparisons.append(dict(seed=seed, alphabet=alphabet, input=n,
                                                        arm=arm, context=context, active=int(context == 1024),
                                                        tokens=actual[0], ids_sha256=actual[1], text_sha256=actual[2],
                                                        draft=actual[3], accepted=actual[4]))
                        text = log.read_text(encoding="utf8", errors="replace")
                        orders.update((context, int(enabled), *r) for r in order_check(
                            text, enabled and context == 1024))
                print("checked", stem, len(comparisons), flush=True)
    active_count = len(seeds) * len(alphabets) * 2 * len(lengths)
    require(sum(r["active"] for r in comparisons) == active_count, "incomplete active grid")
    require(len(comparisons) - active_count == 2 * len(lengths), "incomplete fallback grid")
    if not smoke:
        with (BASE / "graph_pairs.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(comparisons[0]))
            w.writeheader()
            w.writerows(comparisons)
        with (BASE / "graph_order.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("context,requested,active,width,topk,mix,post,comb,first_expert".split(","))
            w.writerows(sorted(orders))
    print(json.dumps(dict(active_pairs=sum(r["active"] for r in comparisons),
                          fallback_pairs=sum(1 - r["active"] for r in comparisons),
                          order_signatures=len(orders),
                          executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("server", type=Path)
    parser.add_argument("--smoke", action="store_true")
    opt = parser.parse_args()
    run(opt.repo.resolve(), opt.source.resolve(), opt.server.resolve(), opt.smoke)
