"""Validate edit latency and muPTI frames, including deferred and rejected drafts."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
from agent_rewrite import rows, audit, matched
from agent_tool_trace import coverage
from agent_tools import check, compare

HERE = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/rewrite"
EDITS = ("python_18_173_3", "ini_15_209_3")
VARIANTS = {"base4": "base4", "copy4": "base4", "copy5": "base4",
            "base16": "base4", "copy16": "base16"}


def edits(base=HERE):
    reference = rows(base/"base4/tools4.jsonl")
    for label, control in VARIANTS.items():
        tool = rows(base/label/"tools4.jsonl")
        if len(tool) != 3 or tool[0]["rows"] != 4 or not check(tool)["valid"]:
            raise ValueError("invalid tool task")
        compare(reference, tool)
        for name in EDITS:
            ref = rows(base/control/(name+".jsonl"))
            data = rows(base/label/(name+".jsonl"))
            if len(data) != 3:
                raise ValueError("three calls required")
            matched(ref, data)
            verified = audit(data)
            first = verified[0]
            repeated = verified[1:]
            if (data[0]["kind"] != name.split("_")[0] or data[0]["fresh"]
                    or any(r["cached_tokens"] != r["prompt_tokens"]-4 for r in data[1:])
                    or len({r["reply_sha256"] for r in data}) != 1):
                raise ValueError("wrong fixture, answer or reuse pattern")
            yield dict(label=label, task=name, comparison=control, first_s=first["ttot"],
                       tool_wall_s=check(tool)["wall_s"], tokens=first["tokens"],
                       ttft_s=median(r["ttft"] for r in repeated),
                       decode_tps=median(r["model_tps"] for r in repeated),
                       full_tps=median(r["end_to_end_tps"] for r in repeated),
                       **matched(ref, data, True))


def counters(info):
    valid = info["valid_records"]
    by_kind = info["by_kind"]
    unplaced, sizes = info["undated_copies"], info["undated_bytes"]
    if (not 0 < valid == sum(by_kind.values()) or set(unplaced) != set(sizes)
            or set(unplaced)-{"1", "2"}
            or any(type(x) is not int or x <= 0 for d in (by_kind, unplaced, sizes) for x in d.values())
            or any(sizes[k] < count for k, count in unplaced.items())):
        raise ValueError("inconsistent activity counters")
    n = valid+sum(unplaced.values())
    if info["status"] != f"muPTI records={n} dropped=0 errors=0":
        raise ValueError("muPTI reported a loss or record count changed")
    return n


def groups(data, reply, limit):
    all_frames = coverage(data)
    target = [x for x in data if x["nodes"] == 4993]
    draft = [x for x in data if x["nodes"] == 396+5*limit]
    updates = [x for x in data if x["nodes"] == 25]
    if (len(target)+len(draft)+len(updates) != len(data) or len(updates) != len(target)
            or any(x["last_query_positions"] != 0 for x in updates)
            or any(x["last_query_positions"] != 4 for x in draft)):
        raise ValueError("unexpected graph partition")
    n = reply["completion_tokens"]-reply["accepted"]
    initial = reply["prompt_tokens"]-reply["cached_tokens"]
    tokens = sum(x["last_query_positions"] for x in target)
    if (n != len(target) or not target or target[0]["last_query_positions"] != initial
            or tokens != initial+n-1+reply["draft_tokens"]):
        raise ValueError("target positions do not account for the accepted and rejected drafts")
    columns = ("gate", "up", "down", "query", "a", "b", "attention", "hc", "head", "repeat")
    for x in data:
        if sum(x[k+"_ns"] for k in columns) > x["span_ns"]:
            raise ValueError("operator coverage exceeds graph")
    times = {k: sum(x[k+"_ns"] for x in target)*1e-9 for k in (*columns, "span")}
    if data[-1]["begin_ns"]+data[-1]["span_ns"] > reply["total_ns"]:
        raise ValueError("request shorter than graph coverage")
    return dict(target_graphs=n, drafter_graphs=len(draft), positions=tokens,
                rejected=reply["draft_tokens"]-reply["accepted"],
                widths=dict(Counter(r["last_query_positions"] for r in target)),
                target_s=times["span"], other_graph_s=all_frames["host_s"]-times["span"],
                expert_s=times["gate"]+times["up"]+times["down"],
                projection_s=times["query"]+times["a"]+times["b"],
                **{k+"_s": times[k] for k in ("attention", "hc", "head", "repeat")})


def traces(base=HERE):
    d = base/"mupti"
    metadata = json.loads((d/"capture.json").read_text())
    if set(metadata) != set(map(str, range(16, 22))):
        raise ValueError("missing capture")
    for i in range(16, 22):
        label = ("base4", "copy5", "copy16")[(i-16)//2]
        fixture = EDITS[i % 2]
        ref = rows(base/label/(fixture+".jsonl"))[1]
        for stage, count in (("warm", 2), ("repeat", 2), ("profile", 1)):
            stream = rows(d/f"{i}-{stage}.jsonl")
            if len(stream) != count or not all(x["exact"] for x in audit(stream)):
                raise ValueError("invalid warmup, trace or follow-up")
            for r in stream[int(stage == "warm"):]:
                for k in ("payload_sha256", "reply_sha256", "prompt_tokens", "cached_tokens",
                          "completion_tokens", "accepted", "draft_tokens"):
                    if r[k] != ref[k]:
                        raise ValueError(f"changed stream {i} {stage} {k}")
        with (d/f"{i}.csv").open() as f:
            data = [{key: int(val) for key, val in r.items()} for r in csv.DictReader(f)]
        info = metadata[str(i)]
        yield dict(id=i, variant=label, task=fixture, records=counters(info),
                   undated_copies=sum(info["undated_copies"].values()), **groups(data, stream[0], (4, 5, 16)[(i-16)//2]))


if __name__ == "__main__":
    for row in (*edits(), *traces()):
        print(json.dumps(row))
