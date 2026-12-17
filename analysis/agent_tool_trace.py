"""Read host graph summaries with their matching loader and stream records."""
from pathlib import Path
import csv
import re
from agent_long import audit
from agent_tools import check, rows

ROOT = Path(__file__).resolve().parents[1]/"measurements/agent-ttot"
HERE = ROOT/"tools/mupti"


def coverage(graphs):
    previous = 0
    for i, r in enumerate(graphs):
        if (r["graph"] != i+1 or r["nodes"] < 1 or r["span_ns"] <= 0
                or r["begin_ns"] < previous or (i == 0 and r["begin_ns"] != 0)
                or min(r.values()) < 0
                or sum(r[k+"_ns"] for k in ("gate", "up", "down", "query", "a", "b", "attention")) > r["span_ns"]
                or max(r["device_ns"], r["sync_ns"]) > r["span_ns"]):
            raise ValueError("bad graph timeline")
        previous = r["begin_ns"]+r["span_ns"]
    if not graphs:
        raise ValueError("no host markers")
    def seconds(*labels):
        return sum(r[k+"_ns"] for r in graphs for k in labels)*1e-9
    return dict(graphs=len(graphs), host_s=seconds("span"), experts_s=seconds("gate", "up", "down"),
                projections_s=seconds("query", "a", "b"), attention_s=seconds("attention"),
                device_s=seconds("device"), synchronize_s=seconds("sync"))


def reports():
    reference = rows(ROOT/"ag3long/long-arrival.jsonl")
    lines = (HERE/"status.txt").read_text().splitlines()
    if len(lines) != 3:
        raise ValueError("missing capture")
    for i, name in enumerate(("trace", "tool4", "tool86"), 13):
        log = re.fullmatch(r"muPTI records=(\d+) dropped=0 errors=0", lines[i-13])
        if not log or int(log[1]) < 1:
            raise ValueError("incomplete activity stream")
        with (HERE/f"{i}.csv").open() as f:
            graphs = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
        stats = coverage(graphs)
        records = rows(HERE/f"{name}.jsonl")
        if i == 13:
            pair = audit(records, "tail", reference)
            stats.update(wall_s=pair["seconds"], matches=pair["matches"])
        else:
            task = check(records)
            if not task["valid"] or len(records) != 3:
                raise ValueError("invalid task")
            stats.update(wall_s=task["wall_s"])
        if stats["wall_s"] < stats["host_s"]:
            raise ValueError("graphs outside client window")
        yield i, int(log[1]), stats


if __name__ == "__main__":
    for row in reports():
        print(*row)
