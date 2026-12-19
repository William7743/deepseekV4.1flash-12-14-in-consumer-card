"""Audit the second S4000 trial, with and without the fifth-position veto."""
import hashlib
import json
from pathlib import Path

import verification as v
from routed_flow import MATCH, require
from early_io import sha
import fresh_wait_cases as cases

ROOT=v.ROOT
DATA=ROOT/"measurements/verify-waits"
SRC=ROOT/"experiments/verify-waits"
PILOTS=dict(ref="host76a",audit="audit77a",plain="plain77a",dma="dma77a",pump="pump77a")
ORDER=[tag.replace("w","x",1) for tag in v.ORDER]


def transfers(text,label,device):
    transfers=v.gate.records(text,"M77")
    polls=v.gate.records(text,"I77")
    require(len(transfers)==int(label in ("audit","dma","pump")), "wrong transfer path")
    require(len(polls)==int(label in ("audit","pump")), "wrong polling path")
    totals={}
    if transfers:
        t=transfers[0]
        counts=v.gate.records(text,"C70")
        require(len(counts)==1 and t["copies"]==counts[0]["fused"]>0
                and device["borrowed"]==counts[0]["rows"]
                and t["bytes"]==5120*4*device["borrowed"]
                and t["checked"]==t["bytes"]*int(label=="audit"),"unbalanced readback")
        totals.update(t)
    if polls:
        entry=polls[0]
        require(0<entry["hit"]<=entry["polls"] and entry["hit"]<=entry["done"]<=32*entry["hit"],
                "early completion counters")
        totals.update(entry)
    return totals


def read(data,tag,label,pilot=False):
    installed=label=="base"
    period,rows=v.prior.read(data,tag,"base" if installed else "cost",pilot=pilot,
                             question_module=cases,prefix="x")
    log=(data/tag/"events.txt").read_text(encoding="utf8")
    blocks=v.prior.sections(log)
    for key in ("G76","P76","I77","M77","D74","V75"):
        require(len(v.gate.records(log,key))==sum(len(v.gate.records(s,key))for s in blocks),
                "unexpected instrumentation in restored history")
    for item,text,q in zip(rows,blocks,period["code"],strict=True):
        item["profile"]=label
        item["gate"]=v.gate.gate_audit(text,int(label=="old"))
        item["cache"]=v.reserve.validate_cache(text,"base" if installed else "warm",label=="audit")
        item["graphs"]=v.graph_audit(text,"base" if installed else "host")
        item["transfer"]=transfers(text,label,item["graphs"].get("device",{}))
        item["read_bytes"]=q["decode_bytes"]
        item["stream_ms"]=(q["content_ns"][-1]-q["content_ns"][0])/1e6
        item["close_ms"]=(q["total_ns"]-q["content_ns"][-1])/1e6
        if not installed:
            require(len(item["graphs"]["steps"])==item["counters"]["passes"], "missing target pass")
    return period,rows


def validate(data,plan,decision,guard):
    require(sha(data/"frozen77.json")==decision["plan"]==guard["plan"] and
            sha(data/"selection77.json")==guard["chosen"] and
            plan["previous"]==sha(v.DATA/"frozen76.json"),"manifest identity")
    require(sha(Path(cases.__file__))==plan["questions"],"holdout source")
    content={k:[cases.payload(k)]for k in sorted(cases.CASES)}
    require(hashlib.sha256((json.dumps(content,indent=2,sort_keys=True)+"\n").encode()).hexdigest()
            ==plan["request_file"],"holdout payloads")
    require(plan["dev"]==PILOTS and plan["warmup_pairs"]==2 and
            [p["tag"]for p in plan["runs"]]==ORDER,"schedule")
    before=v.gate.load(v.DATA/"frozen76.json")
    previous=v.gate.load(v.DATA/"guard76.json")
    require(plan["table"]==guard["table"]==v.gate.TABLE and guard["include"]==previous["include"]
            and plan["drivers"]==before["drivers"] and plan["parts"]["base"]==before["parts"]["base"],
            "changed control")
    require(sha(SRC/"install77.py")==plan["source"]["install77.py"],"overlay identity")
    for f,digest in previous["source"].items():
        if f not in ("s35-chain.h","s52-finish.h","device70.cuh"):
            require(guard["source"][f]==digest,"unrelated build change")
    require(set(plan["flags"])=={"old","plain","dma","pump","audit"},"profile roster")
    for key,flags in plan["flags"].items():
        expected=dict(before["flags"]["host"],S74_GATE=int(key=="old"),
                      S77_DMA=int(key in ("dma","pump","audit")),
                      S77_POLL=int(key in ("pump","audit")),S77_AUDIT=int(key=="audit"))
        if key=="audit":expected["E52_CHECK"]=1
        require(flags==expected,"changed experimental condition")
        for name,digest in plan["parts"]["old"].items():
            if not name.endswith(".sh"):
                require(plan["parts"][key][name]==digest,"different experimental binaries")
    require(guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868 and guard["all_exited"]
            and not guard["service_active_before"] and not guard["service_active_after"]
            and 0<guard["main_s"]==guard["build_through_exit_s"]<=guard["hard_cap_s"]<=900,
            "snapshot or time limit")
    # The original exporter inadvertently used fresh76.json for transfer_time.
    # Keep that file unchanged. A separate stat record binds both source files
    # and the actual upload time of fresh77.json to their exact byte digests.
    sidecar=v.gate.load(data/"transfer77.json")
    expected={"fresh77.json":plan["request_file"],"fresh76.json":before["request_file"],
              "frozen77.json":guard["plan"],"selection77.json":guard["chosen"],
              "guard77.json":sha(data/"guard77.json")}
    require({k:row["sha256"] for k,row in sidecar.items()}==expected,"transfer evidence")
    mt={k:row["mtime_ns"] for k,row in sidecar.items()}
    require(mt["fresh76.json"]//10**9==guard["transfer_time"]==previous["transfer_time"] and
            mt["frozen77.json"]//10**9==guard["freeze_time"] and
            mt["selection77.json"]//10**9==guard["selection_time"] and
            mt["frozen77.json"]<mt["selection77.json"]<mt["fresh77.json"]
            <=int(guard["windows"][8].split()[2])*10**9,"selection after exposure")
    order=[r["tag"]for r in guard["periods"]]
    require(order==list(PILOTS.values())[1:]+ORDER and len(guard["windows"])==len(order)*2,
            "incomplete run")
    last=int(previous["windows"][-1].split()[2])
    for i,tag in enumerate(order):
        a,b=[s.split()for s in guard["windows"][2*i:2*i+2]]
        require(a[:2]==["begin",tag] and b[:2]==["end",tag] and last<=int(a[2])<int(b[2])
                and b[-1]=="0","overlapping servers")
        last=int(b[2])
    require(all(p["draft"]==p["restores"]==3 and p["pruned"]>0 and p["server_exit"]==p["client_exit"]==0
                for p in guard["periods"]),"bad restoration or exit")


def choose(data,decision):
    runs,details,eligible={},{},{}
    for name,tag in PILOTS.items():
        if name=="ref":
            runs[name],details[name]=v.read(v.DATA,tag,"host",True)
        else:
            runs[name],details[name]=read(data,tag,name,True)
    for name,run in runs.items():
        a,b=runs["ref"]["all_rows"],run["all_rows"]
        diffs=[[i,k]for i,(x,y)in enumerate(zip(a,b,strict=True)) for k in MATCH if x[k]!=y[k]]
        rate=[q["code"]["median_decode_tokens_s"] for q in details[name]]
        score=min(y/x["code"]["median_decode_tokens_s"]for x,y in zip(details["ref"],rate,strict=True))
        logged=decision["scores"][name]
        require(diffs==logged["diffs"] and abs(score-logged["ratio"])<1e-8 and
                all(abs(x-y)<1e-8 for x,y in zip(rate,logged["rate"],strict=True)),"pilot measurement")
        if name=="audit":require(not diffs,"audit drift")
        if name in ("plain","dma","pump") and not diffs:eligible[name]=score
    require(eligible,"no eligible candidate")
    pick=next(k for k in ("plain","dma","pump") if k in eligible and eligible[k]*1.005>=max(eligible.values()))
    require(decision["selected"]==pick,"post-hoc selection")
    return pick,details


def timer_repeat(data=DATA):
    plan=v.gate.load(data/"clock77-plan.json")
    guard=v.gate.load(data/"clock77-guard.json")
    trial=v.gate.load(data/"frozen77.json")
    main=v.gate.load(data/"guard77.json")
    require(plan["plan"]==sha(data/"frozen77.json") and
            guard["plan"]==sha(data/"clock77-plan.json") and
            plan["settings"]=={"S76_CLOCK":0} and plan["reference"]=="x1xold","repeat identity")
    require(guard["snapshot_exact"] and guard["restores"]==3 and guard["server_exit"]==guard["client_exit"]==0
            and int(main["windows"][-1].split()[2])<=guard["begin"]<guard["end"]
            and guard["within_second_trial_s"]<=900,"repeat duration or restoration")
    for name,digest in trial["parts"]["old"].items():
        if not name.endswith(".sh"):require(plan["parts"][name]==digest,"different repeat libraries")
    # The read helper infers group 1 from position 1 of the tag. For a separate
    # named diagnostic pass the group explicitly.
    tag=plan["trial"]
    ref,_=read(data,"x1xold","old")
    candidate,rows=v.prior.read(data,tag,"cost",question_module=cases,prefix="x",case_group=1)
    text=(data/tag/"events.txt").read_text(encoding="utf8")
    require(not v.gate.records(text,"P76") and v.gate.records(text,"G76"),"clock toggle")
    block=v.prior.sections(text)[0]
    v.gate.gate_audit(block,1)
    v.reserve.validate_cache(block,"warm",False)
    diffs=[[i,k] for i,(x,y) in enumerate(zip(ref["warm"]+ref["all_rows"],candidate["warm"]+candidate["all_rows"],strict=True))
           for k in MATCH if x[k]!=y[k]]
    return dict(case="x01",known_repeat=True,differences=diffs,detail=rows[0],seconds=guard["within_second_trial_s"])


def audit(data=DATA):
    plan,decision,guard=[v.gate.load(data/(k+"77.json")) for k in ("frozen","selection","guard")]
    validate(data,plan,decision,guard)
    pick,pilots=choose(data,decision)
    groups={k:{} for k in ("base","old","new")}
    details={k:[] for k in groups}
    for run in plan["runs"]:
        key,i,tag=run["arm"],run["group"],run["tag"]
        require(tag==f"x{i}x{key}" and run["learn"]=="L,L" and run["exposure"]==f"x{i:02},L","case schedule")
        groups[key][i],items=read(data,tag,pick if key=="new" else key)
        details[key]+=items
    require(len({g["code"][0]["payload_sha256"]for g in groups["new"].values()})==3,"duplicate prompts")
    comparisons={a+"_to_"+b:v.prior.compare(groups,a,b)for a,b in
                 (("base","new"),("old","new"),("base","old"))}
    totals={k:v.aggregate(details[k])for k in ("old","new")}
    reached=sum(x["code"]["median_decode_tokens_s"]>=31 for x in details["new"])
    passed=reached==3 and all(not p["differences"] and p["long_guard"]
                               for name,p in comparisons.items() if name.endswith("_new"))
    return dict(choice=pick,pilots=pilots,details=details,totals=totals,comparisons=comparisons,repeat=timer_repeat(data),
                at_31=reached,passed=passed)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
