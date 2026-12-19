"""Audit the short, single-user S4000 compute experiment using local records."""
from pathlib import Path
import hashlib
import json
import re
import sys

from early_io import digest, fields, sha
from pass_cost import generation, period
from routed_flow import MATCH, cycle_budget, metrics, require, summarize, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements/compute"
sys.path.insert(0, str(ROOT / "scripts"))
import fresh_compute_cases as fresh
import fresh_switch_cases as prior

ORDER = ["k1xbase","k1xcontrol","k1xnew","k2xnew","k2xcontrol","k2xbase",
         "k3xcontrol","k3xnew","k3xbase"]
PILOTS = ("proof70a","ctrl70d","full70d","dense70d")


def last(log, label):
    lines = [s for s in log.splitlines() if s.startswith(label)]
    require(bool(lines), "missing " + label)
    return fields(lines[-1],label)


def hardware_counters(log, mode, verify=False):
    """Read only the appropriate counters for a profile. Some are periodic snapshots."""
    if mode == "base":
        require("C70 " not in log and "C72 " not in log, "unexpected compute path")
        return {}
    aio = fields(log,"S52 posted")
    require(aio["done"]==aio["posted"]>0 and aio["errors"]==aio["refused"]==0
            and aio["compared"]==(24 if verify else 0), "AIO verification")
    counters = last(log,"C72 calls=")
    require(counters["calls"] >= 500 and counters["tasks"] > 0, "missing tile work")
    result = dict(counter_sample=counters, frames=fields(log,"S51 frames=")["frames"],
                  aio_reads=aio["done"])
    if mode == "control":
        require(not counters["packed_bytes"] and not counters["gpu_values"] and
                not counters["shared_values"] and "C71 issued=" not in log, "invalid control")
    else:
        pending = last(log, "C71 issued=")
        require(pending["issued"]==pending["joined"]>0 and counters["shared_values"]>0,
                "dense submission")
        result["dense_joined_at_least"]=pending["joined"]
    if mode == "fused":
        records=fields(log,"C70 fused=")
        require(records["fused"]>0 and records["rows"]>0 and not records["fallback"]
                and counters["gpu_values"]>0, "device route disabled")
        require(records["audit"]==(records["rows"] if verify else 0)
                and (counters["packed_bytes"]>0)==verify, "verification in wrong mode")
        result.update(fused_calls=records["fused"], resident_rows=records["rows"],
                      packed_bytes_checked=records["audit"]*9*292)
    else:
        require("C70 fused" not in log, "unexpected fusion")
    if verify:
        for prefix,key in (("S35 chain=","fp32"),("S47 reduction=","checked"),
                           ("S29 shared_calls=","checked"), ("S47 dense=","checked")):
            count=last(log,prefix)[key]
            require(count>0, "incomplete output check")
            result[prefix.split()[-1].rstrip("=")+"_verified_min"]=count
        require(last(log,"S35 chain=")["fallback"]==0,"unexpected route fallback")
    return result


def read(data,tag,mode,group=None):
    pilot=group is None
    key="u02" if pilot else f"k{group:02}"
    meta=prior.payload(key) if pilot else fresh.payload(key)
    phases=[]
    for name in ("learn","exposure"):
        rows=period(data/tag/(name+".jsonl"))
        phases.append(validate(rows,tag,name,2 if pilot else group,cap=4 if mode=="base" else 5,
                               prefix=key[0],warmup_pairs=2))
    warm,(code,first,second)=phases
    require(code["payload_sha256"] == digest(meta) and code["events"] == 128,
            "unexpected code request")
    log=(data/tag/"events.txt").read_text(encoding="utf8")
    verified=tag=="proof70a"
    counters=hardware_counters(log,mode,verified)
    if not verified and mode!="base":
        counters["verification_batches"]=generation(log,code)
    record=dict(tag=tag,mode=mode,workload=key,inputs=code["prompt_tokens"],
                cached=code["cached_tokens"],output=code["events"],
                code=metrics([code]),long=metrics([first,second]),
                return_s=second["through_body_ns"]/1e9,accept=code["accepted"],
                draft=code["draft_tokens"],decode_gb=code["decode_bytes"]/1e9,
                budget=cycle_budget(code,4 if mode=="base" else 5),counters=counters)
    return dict(warm=warm,code=[code],long=[first,second],returns=[second]),record


def comparison(arms, reference, candidate):
    keys=sorted(set(arms[reference]) & set(arms[candidate]))
    require(keys,"no paired groups")
    pairs={x:[]for x in ("warm","code","long","returns")}
    diffs=[]
    for group in keys:
        for phase in pairs:
            before,after=(arms[arm][group][phase] for arm in (reference,candidate))
            for x,y in zip(before,after,strict=True):
                names=MATCH if reference=="base" and phase=="code" else MATCH+("draft_tokens","accepted")
                bad=[k for k in names if x[k]!=y[k]]
                if bad:diffs.append([group,phase,x["trial"],x["index"],bad])
                pairs[phase].append((x,y))
    result=dict(groups=keys,differences=diffs)
    for phase,seq in pairs.items():
        if any(d[1]==phase for d in diffs):
            result[phase]={"comparable":False,
                           "base":metrics([x for x,_ in seq]),"new":metrics([y for _,y in seq])}
        else:
            result[phase]=summarize(seq)
    result["long_guard"]=(not any(d[1] in ("warm","long","returns") for d in diffs)
                          and result["long"]["new_minus_base"]["median_decode_tokens_s"]>=0
                          and result["returns"]["new_minus_base"]["median_through_body_s"]<=0)
    result["all_at_31"]=all(metrics([y])["median_decode_tokens_s"]>=31 for _,y in pairs["code"])
    result["passed"]=(not diffs and result["long_guard"] and result["all_at_31"])
    return result


def audit(data=DATA):
    plan,decision,guard=(json.loads((data/(name+"70.json")).read_text(encoding="utf8"))
                         for name in ("frozen","selection","guard"))
    require(plan["questions"]==sha(Path(fresh.__file__)),"questions changed")
    p={k:[fresh.payload(k)] for k in fresh.CASES}
    require(hashlib.sha256((json.dumps(p,sort_keys=True,indent=2)+"\n").encode()).hexdigest()
            ==plan["request_file"],"request changed")
    require(decision["frozen"]==guard["plan"]==sha(data/"frozen70.json") and
            guard["chosen"]==sha(data/"selection70.json"),"protocol changed")
    require([x["tag"] for x in plan["runs"]]==ORDER and plan["warmup_pairs"]==2,"protocol order")
    require(guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868 and
            guard["all_exited"] and not guard["service_active_before"] and
            not guard["service_active_after"] and 0<guard["build_through_exit_s"]<=guard["hard_cap_s"]<=900,
            "cleanup or budget")
    for field in ("scalar","host","gpu"):
        require(re.search(r"(?:mismatches|different|failures)=0(?: |$)",guard[field]),"numerical check")
    for name, checksum in guard["source"].items():
        file=ROOT/"experiments/compute"/Path(name).name
        if file.is_file():require(sha(file)==checksum, "header source changed")
    require({"src/s35-chain.h","src/s31-shared.h","src/vector70.h","src/host70.h",
             "tensor/experts.mu","tensor/rows.mu","tensor/gate70.cuh","tensor/device70.cuh",
             "tensor/pack70.cuh","tensor/dense70.cuh"}==set(guard["source"]),"missing source hashes")
    require(all(row["server_exit"]==row["client_exit"]==0 and row["restores"]==row["draft"]==3
                and row["pruned"]>0 for row in guard["periods"]), "unverified restore or score selector")
    runs=[row["tag"] for row in guard["periods"]]
    require(runs[:4]==list(PILOTS) and runs[4:] in (ORDER, ORDER[:-1]),"missing or reordered period")
    require(len(guard["windows"])==2*len(runs),"clock pairs")
    end=0
    for i,t in enumerate(runs):
        a,b=(x.split() for x in guard["windows"][i*2:i*2+2])
        require(a[:2]==["begin",t] and b[:2]==["end",t] and b[-1]=="0" and
                end<=int(a[2])<int(b[2]),"nonserial execution")
        end=int(b[2])
    for profile in ["fused","dense"]:
        for name, value in plan["parts"]["control"].items():
            if not name.endswith(".sh"):
                require(plan["parts"][profile][name]==value, "candidate binary mismatch")
    require(plan["flags"]["fused"]["S70_FUSE"]==1 and plan["flags"]["dense"]["S70_FUSE"]==0
            and plan["flags"]["control"]["S70_FUSE"]==0,"wrong fusion flags")
    pilots=[]
    reference=None
    for tag,mode in zip(PILOTS,("fused","control","fused","dense")):
        rows,rec=read(data,tag,mode)
        values=[tuple(r[k] for k in MATCH+("draft_tokens","accepted"))
                for key in ("warm","code","long") for r in rows[key]]
        if reference is None:reference=values
        require(values==reference,"pilot output changed")
        if tag!="proof70a":
            require(abs(rec["code"]["median_decode_tokens_s"]-decision["screen"][mode])<1e-8,"pilot score")
        pilots.append(rec)
    scores=decision["screen"]
    selected="dense" if scores["dense"]>1.015*scores["fused"] else "fused"
    require(decision["selected"]==selected,"unexpected selection")
    arms={a:{} for a in ("base","control","new")}
    results=[]
    for r in plan["runs"]:
        if r["tag"] not in runs:continue
        tag,group,arm=r["tag"],r["group"],r["arm"]
        require(tag==f"k{group}x{arm}" and r["learn"]=="L,L" and r["exposure"]==f"k{group:02},L",
                "bad label")
        rows,rec=read(data,tag,selected if arm=="new" else arm,group)
        arms[arm][group]=rows
        results.append(rec)
    require(len({pair["code"][0]["payload_sha256"] for pair in arms["new"].values()})==3,
            "reused prompt")
    comparisons={f"{a}_to_{b}":comparison(arms,a,b)
                 for a,b in (("control","new"),("base","new"),("base","control"))}
    passed=all(comparisons[x]["passed"] for x in ("control_to_new","base_to_new")) and len(arms["base"])==3
    return dict(selected=selected,passed=passed,pilots=pilots,measurements=results,comparisons=comparisons,
                at_31=sum(r["code"]["median_decode_tokens_s"]>=31 for r in results if r["tag"].endswith("new")))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
