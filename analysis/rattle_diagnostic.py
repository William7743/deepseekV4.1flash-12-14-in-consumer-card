"""Observe matched decisions and the remaining stream-time budget without replaying prompts."""
import json
from statistics import median

import rattle_policy as gate
import rattle_reserve as cache
from routed_flow import require


def issued(segment):
    # Key by offset after the first visible token. A pass j in one run
    # need not begin at the same position as pass j in another.
    ds = gate.records(segment,"D73")
    cuts = {r["step"]:r for r in gate.records(segment,"D74")}
    out = {}
    pos = 0
    for row in ds:
        g = cuts.get(row["step"])
        out[pos] = dict(row,clipped=(g is not None and g["prior"]>g["issue"]))
        pos += row["kept"] + 1
    require(pos==127, "this alignment requires every pass to be speculative")
    return out


def align(data=gate.DATA):
    result=[]
    for i in range(1,4):
        records=[]
        for side in ("old","new"):
            folder=data/f"z{i}x{side}"
            text=gate.prior.sections((folder/"events.txt").read_text(encoding="utf8"))
            q=gate.prior.period(folder/"exposure.jsonl")[0]
            require(len(text)==1,"wrong request count")
            stats=gate.prior.account(text[0],q,"cost")
            require(stats["verified_blocks"]==stats["passes"], "ordinary pass in series")
            gate.gate_audit(text[0],int(side=="new"))
            records.append((q,issued(text[0])))
        (q,a),(r,b)=records
        require(all(q[k]==r[k] for k in gate.MATCH), "unmatched question or answer")
        for offset,row in b.items():
            if not row["clipped"]:
                continue
            neighbor=a.get(offset)
            if not neighbor:
                kind="different start"
            elif (neighbor["p4"],neighbor["p5"])!=(row["p4"],row["p5"]):
                kind="different rounded scores"
            elif neighbor["issue"]!=5:
                kind="control also short"
            elif neighbor["kept"]==5:
                kind="control accepted five"
            else:
                kind="control rejected a suffix"
            result.append(dict(case=r["workload"],offset_after_first=offset,
                               p4=row["p4"],p5=row["p5"],kept=row["kept"],
                               control_kept=None if not neighbor else neighbor["kept"],
                               control_issued=None if not neighbor else neighbor["issue"],comparison=kind))
    return result


def budget(row):
    s=row["counters"]
    measured=row["stream_ms"]
    target=1000*(row["output"]-1)/31
    deficit=measured-target
    selection=s["target_sampler_ms"]+s["draft_sampler_ms"]
    require(0<=selection<=s["attempt_draft_ms"]+s["attempt_verify_ms"],"sampling scope")
    # The model work can overlap with other work. Treat the complete measured
    # sum as recoverable only to give this isolated lever the benefit of doubt.
    return dict(case=row["workload"],passes=s["passes"],verified=s["verified_blocks"],
                measured_ms=measured,target_ms=target,over_ms=deficit,
                per_pass_ms=measured/s["passes"],budget_per_pass_ms=target/s["passes"],
                improvement_pct=100*max(0,deficit)/measured,
                logged_sampling_ms=selection,
                rate_if_logged_sampling_free=1000*(row["output"]-1)/(measured-selection))


def audit():
    runs=cache.audit()
    a,b=runs["details"]["old"],runs["details"]["new"]
    changes=[]
    for left,right in zip(a,b,strict=True):
        require(left["workload"]==right["workload"],"order")
        change=dict(case=left["workload"],
                    ttft_ms=1000*(right["code"]["median_ttft_s"]-left["code"]["median_ttft_s"]),
                    stream_ms=right["stream_ms"]-left["stream_ms"],
                    after_ms=right["final_text_to_body_ms"]-left["final_text_to_body_ms"],
                    full_ms=1000*(right["code"]["median_http_s"]-left["code"]["median_http_s"]))
        require(abs(change["ttft_ms"]+change["stream_ms"]+change["after_ms"]-change["full_ms"])<1e-5,
                "time components")
        changes.append(change)
    return dict(comparisons=align(),headroom=[budget(r) for r in b],
                median_close_ms=[median(r["final_text_to_body_ms"] for r in group) for group in (a,b)],
                timing_changes=changes)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
