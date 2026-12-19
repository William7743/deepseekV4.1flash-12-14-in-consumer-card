"""CPU-only order and output test, including a cross-boundary return."""
import csv
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "pass-cost"
ORDER = re.compile(r"ROUTE68 width=(\d+) before=(\d+) after=(\d+) mix=(\d+) gate=(\d+)")


class Fixture:
    def __init__(self, early):
        self.early = early

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, args, **kw):
        a = list(args)
        a[a.index("--ctx-size")+1] = "5120"
        kw["env"].update(S4_ROUTE68=str(self.early), S4_ROUTE68_CHECK="1")
        return subprocess.Popen(a, **kw)


def main(src, binary, dst):
    sys.path[:0] = [str(BASE), str(src / "gguf-py")]
    from make_fixture import generate
    spec = importlib.util.spec_from_file_location("streams", BASE / "check-streams.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tgt, draft = tmp / "t.gguf", tmp / "d.gguf"
        generate(tgt, kind="target", seed=77418, alphabet=8, shared_tail=True, context_length=8192)
        generate(draft, kind="draft", seed=77418, alphabet=8, context_length=8192)
        out = []
        for arm in ("greedy", "follow5"):
            ref = {}
            for enabled in (0, 1):
                mod.subprocess = Fixture(enabled)
                spec = int(arm == "follow5")
                log = tmp / f"{arm}-{enabled}.log"
                with mod.server(binary, tgt, draft if spec else None, log, 0, 4+spec,
                                layout=spec, lazy=spec, follow=spec) as port:
                    for i, (n, count) in enumerate(((77, 64), (4110, 24), (73, 64),
                                                    (4084, 42), (4141, 24), (51, 64))):
                        start = log.stat().st_size
                        row = mod.tagged(port, 50917+i, n, count, log, arm)
                        sample = log.read_bytes()[start:].decode("utf8", "replace")
                        observed = [list(map(int, x)) for x in ORDER.findall(sample)]
                        if not enabled:
                            assert not observed
                            ref[i] = row
                        else:
                            assert row == ref[i], (arm, i, "control difference")
                            assert all(0 < w <= 6 and a < b < g and a < m < g
                                       for w,b,a,m,g in observed), observed[:2]
                            if n > 4096:
                                assert not observed, ("large sequence used fast graph", n)
                            if n < 100:
                                assert observed, ("no new short graph", arm, i)
                            out.append((arm, i, n, count, len(observed), row[3], row[4], row[5], row[6]))
                        print(arm, enabled, i, n, len(observed), flush=True)
        with dst.open("w", newline="", encoding="utf8") as f:
            c = csv.writer(f, lineterminator="\n")
            c.writerow("arm,order,input,output,short_graph_builds,token_hash,text_hash,drafted,accepted".split(","))
            c.writerows(out)


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
