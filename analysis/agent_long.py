"""Audit real server usage, overlapping client timings, resumptions and footprint."""
import argparse
import json
import math
from agent_ttot import D, timing, span
from agent_kernels import check
from decode_tuning import load

# AIPerf generated requests. Commit counts and hashes only.
INPUTS = {
    282: (0.0, 132099, "bdb321d47f6fc4e6e9d9ebce7f6a986091aca7e48a067aea69d8d4afcf6c9954"),
    283: (185.004, 132227, "c626c8eb5c1de7b424260ce84877b4ba2407f41f071b338efa4476c2d247702d"),
    284: (186.162, 132227, "414c467be109bd47c72379fbfe969db1b2d6edbae91c8861d1486865c12d43f0"),
}


def audit(rows, mode, reference=None):
    check(rows, 132096, mode)
    expected = {r["index"]: r for r in (reference or rows)}
    for pos, r in enumerate(rows):
        setting = r["source_offset_s"], r["prompt_tokens"], r["payload_sha256"]
        if setting != INPUTS[r["index"]] or r["prompt_tokens"] < 128*1024:
            raise ValueError("different long prompt or short context")
        if (r["read_bytes"] is None) != (mode == "arrival" and pos < 2):
            raise ValueError("overlapping storage reads must be counted once")
        if r["index"] not in expected:
            raise ValueError("missing reference response")
    if mode == "arrival" and rows[0]["cached_tokens"] != 0:
        raise ValueError("prefix cache present at the start of a new process")
    return dict(seconds=span(rows), read_gb=sum(r["read_bytes"] or 0 for r in rows)/1e9,
                matches=[r["text_sha256"] == expected[r["index"]]["text_sha256"] for r in rows],
                cached=[r["cached_tokens"] for r in rows],
                ttft=[timing(r)["ttft"] for r in rows],
                ttot=[timing(r)["ttot"] for r in rows],
                model_s=[(r["prompt_ms"]+r["predicted_ms"])/1e3 for r in rows],
                completed_s=[(r["offset_ns"]+r["total_ns"])/1e9 for r in rows])


def checkpoints(samples):
    if len(samples)<2:
        raise ValueError("missing samples")
    rows = {}
    previous = None
    for r in samples:
        if r["oom"] != samples[0]["oom"] or min(r["anon"], r["file"], r["reads"]) < 0:
            raise ValueError("memory issue")
        if previous and (r["age_s"] <= previous["age_s"] or
                         any(r[k]<previous[k] for k in ["cpu_s","reads","faults"])):
            raise ValueError("nonmonotonic process data")
        if r.get("task")==0 and r.get("prompt") and r["prompt"] not in rows:
            if r["prompt_s"]<=0 or r["prompt_s"]>r["age_s"] or (
                    rows and (r["prompt"]<=max(rows) or r["prompt_s"]<=rows[max(rows)])):
                raise ValueError("bad progress marker")
            rows[r["prompt"]] = r["prompt_s"]
        previous = r
    return dict(markers=list(rows.items()), peak_anon_gib=max(r["anon"] for r in samples)/2**30,
                peak_rss_gib=max(r["rss_kib"] for r in samples)/2**20,
                oom_kills=samples[-1]["oom"]-samples[0]["oom"],
                last_gpu_marker=max((r.get("indices",0) for r in samples if r.get("device")==1),default=0))


def restore(file):
    r=json.loads(file.read_text())
    if (r["action"]!="restore" or not 0 < r["server_ms"] <= r["total_ns"]/1e6
            or r["tokens"]<128*1024 or min(r["size"],r["total_ns"])<=0
            or not math.isfinite(r["server_ms"]) or r["read_bytes"]<0):
        raise ValueError("bad restore record")
    return r["total_ns"]*1e-9


def dispatch(rows, slots, *, final_draft_cap=0):
    """Relative to request 1, estimate extra client time before the slot starts."""
    if len(rows)!=len(slots) or not slots or slots[0]["dispatch_us"]:
        raise ValueError("different log length or origin")
    if not isinstance(final_draft_cap, int) or final_draft_cap < 0:
        raise ValueError("invalid speculative limit")
    result = []
    end = 0
    for r, s in zip(rows, slots):
        begin = s["dispatch_us"]
        if not end <= begin < s["release_us"]:
            raise ValueError("overlapping slot events")
        end = s["release_us"]
        # The server inserts accepted IDs before it checks each visible stop.
        # Bound unreported positions only for a natural stop from a draft batch.
        extra_positions = s["slot_tokens"] - (r["prompt_tokens"] + r["completion_tokens"] - 1)
        limit = 0
        if final_draft_cap and r.get("finish") in {"tool_calls", "stop"}:
            limit = min(final_draft_cap, r["accepted"], r["draft_tokens"])
        if not 0 <= extra_positions <= limit:
            raise ValueError("different request in slot")
        active_s = (end-begin)/1e6
        extra_s = begin/1e6-r["offset_ns"]/1e9
        residual_s = r["total_ns"]/1e9-active_s-extra_s
        if abs(residual_s)>3:
            raise ValueError("unmatched clocks or response")
        result.append(dict(slot_s=active_s, extra_before_dispatch_s=extra_s,
                           residual_s=residual_s))
        if final_draft_cap:
            result[-1].update(extra_positions=extra_positions)
    return result


def report(directory, baseline):
    ref = load(D/baseline/"long-arrival.jsonl")
    audit(ref,"arrival")
    path = D/directory
    if (path/"long-arrival.jsonl").is_file():
        rows=load(path/"long-arrival.jsonl")
        print(directory, "arrival", audit(rows, "arrival", ref))
        if (path/"events.jsonl").is_file():
            print(directory, "slot", dispatch(rows,load(path/"events.jsonl")))
    if (path/"stats.jsonl").is_file():
        print(directory, "host", checkpoints(load(path/"stats.jsonl")))
    for file in sorted(path.glob("*.jsonl")):
        if file.name in {"stats.jsonl","long-arrival.jsonl","events.jsonl"}:
            continue
        rows=load(file)
        if not rows or rows[0].get("timing")!="tail":
            continue
        res=audit(rows,"tail",ref)
        op=file.with_name(file.stem+"-restore.json")
        if op.exists():
            res["restore_s"]=restore(op)
        print(directory, file.name, res)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", default=["ag3long"])
    parser.add_argument("--baseline",default="ag3long")
    args=parser.parse_args()
    for name in args.directories:
        report(name,args.baseline)
