"""Account for host weights, timing and long-context checks after Rattle gating."""
import hashlib
import json
from pathlib import Path
import sys

import rattle_policy as first
from routed_flow import MATCH, require
from early_io import sha

ROOT = first.ROOT
DATA = ROOT / "measurements/rattle-reserve"
SRC = ROOT / "experiments/rattle-reserve"
sys.path.insert(0, str(SRC))
import fresh_reserve_cases as cases

ORDER = [tag.replace("z","y",1) for tag in first.ORDER]
PILOTS = dict(old="ref75a",large="large75a",warm="warm75a")
UNIT = 946*4096


def validate_cache(text,label,pilot):
    """A dispatch ends after its request-local AIO and cache summaries."""
    release = first.records(text,"V75")
    if label=="base":
        require(not release,"installed path changed")
        return {}
    def one(key):
        entries=first.records(text,key)
        require(len(entries)==1,"one counter per coding turn: "+key)
        return entries[0]
    ring = one("E20 ring")
    reserve = one("S51")
    loads = one("R25")
    io = one("S52")
    require(ring["failed"]==0 and ring["reads"]==loads["prefill"]+loads["decode"]
            and 0<=loads["reread"]<=ring["reads"], "ring read imbalance")
    require(io["posted"]==io["done"]>0 and io["errors"]==io["refused"]==0
            and io["compared"]==(24 if pilot else 0), "incomplete or unchecked reads")
    require(reserve["base"]==1104 and reserve["max"]==(1536 if label=="old" else 6144),
            "wrong sizing mode")
    out = dict(frames=reserve["frames"],headroom_mib=reserve["headroom_mib"],reads=ring["reads"],
               reread=loads["reread"],hits=ring["hits"],prefill=loads["prefill"],decode=loads["decode"],
               posted=io["posted"],compared=io["compared"],waits=io["waits"])
    if label=="old":
        require(not release and reserve["frames"]<=1536, "unexpected reserve")
    else:
        require(len(release)==1,"host buffer was not released")
        r=release[0]
        require(r["cap"]==reserve["frames"] and 1536<r["cap"]<=6144 and
                (reserve["headroom_mib"]+1)*1048576 > r["cap"]*UNIT+(12<<30), "headroom or cap")
        require(0<r["used"]<=r["cap"] and r["used"]+r["scans"]==ring["reads"] and
                r["released"]==1 and r["err"]==0, "allocation lifecycle")
        if not r["scans"]:
            require(not loads["reread"], "unexpected read on an unfilled cache")
        require(r["ahead"]==(min(r["cap"],4096) if label=="warm" else 0) and
                r["ready"]==max(0,r["ahead"]-1536), "incomplete prefault")
        out.update(r)
    return out


def read(data,tag,label,pilot=False):
    mode = "base" if label=="base" else "cost"
    stream,rows=first.prior.read(data,tag,mode,pilot=pilot,question_module=cases,prefix="y")
    log=(data/tag/"events.txt").read_text(encoding="utf8")
    blocks=first.prior.sections(log)
    for name in ("D74","V75"):
        require(len(first.records(log,name))==sum(len(first.records(b,name)) for b in blocks),
                "unexpected long-path event")
    for row,b,q in zip(rows,blocks,stream["code"],strict=True):
        row["profile"]=label
        row["gate"]=first.gate_audit(b,0 if label=="base" else 1)
        row["cache"]=validate_cache(b,label,pilot)
        row["prefill_bytes"]=q["prefill_bytes"]
        row["decode_bytes"]=q["decode_bytes"]
        row["final_text_to_body_ms"]=(q["total_ns"]-q["content_ns"][-1])/1e6
        row["stream_ms"]=(q["content_ns"][-1]-q["content_ns"][0])/1e6
        require(abs(1e3*row["code"]["median_http_s"]-1e3*row["code"]["median_ttft_s"]-
                    row["stream_ms"]-row["final_text_to_body_ms"])<1e-6, "reply timing does not balance")
    return stream,rows


def validate_plan(data,plan,selection,guard):
    # The frozen Windows source had just its last line terminated with CRLF.
    # Recreate its exact bytes after Git's LF normalization. The actual request
    # file and every submitted payload are also checked independently below.
    source=Path(cases.__file__).read_bytes().replace(b"\r\n", b"\n")
    require(source.endswith(b"\n") and
            plan["questions"]==hashlib.sha256(source[:-1]+b"\r\n").hexdigest(),"different holdout")
    resume=first.load(data/"resume75.json")
    require(resume["selection_digest"]==guard["chosen"] and resume["plan"]==guard["plan"]
            and resume["selected"]==selection["selected"] and resume["request_file"]==plan["request_file"]
            and resume["pilot_exit"]==resume["exposures_before_resume"]==0 and resume["initial_queue_exit"]==1
            and resume["selection_written_s"]<resume["input_written_s"]<=resume["first_period_s"]
            and resume["first_period_s"]==int(guard["windows"][6].split()[2])
            and int(guard["windows"][-1].split()[2])<=resume["original_deadline"],"input handoff")
    payloads={k:[cases.payload(k)] for k in sorted(cases.CASES)}
    encoded=(json.dumps(payloads,indent=2,sort_keys=True)+"\n").encode()
    require(hashlib.sha256(encoded).hexdigest()==plan["request_file"], "different request data")
    require(sha(data/"frozen75.json")==selection["plan"]==guard["plan"] and
            sha(data/"selection75.json")==guard["chosen"], "plan identity")
    require(plan["previous"]==sha(first.DATA/"frozen74.json") and
            first.TABLE==guard["table"]==plan["table"] and
            guard["include"]==first.load(first.DATA/"guard74.json")["include"], "different Rattle table")
    require(plan["dev"]==PILOTS and plan["warmup_pairs"]==2 and
            [p["tag"] for p in plan["runs"]]==ORDER, "schedule")
    for f in ("check75.c","reserve75.h","install75.py"):
        require(plan["source"][f]==sha(SRC/f),"unexpected cache source")
    require(guard["source"]["reserve75.h"]==sha(SRC/"reserve75.h") and
            guard["source"]["ggml-cpu.c"]=="4255bde66685198239794c8e87bc55cd3cd333809e0078752a75a273b57b7dc8",
            "different CPU path")
    require(guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868 and guard["all_exited"] and
            not guard["service_active_before"] and not guard["service_active_after"] and
            0<guard["build_through_exit_s"]<=guard["hard_cap_s"]<=900 and
            guard["build_through_exit_s"]<guard["combined_s"]<=guard["combined_cap_s"]<=1770,
            "process boundary or snapshot changed")
    require(guard["checks"]=="PASS bounds=32774 epochs=8 slots=12304", "host checks")
    previous=first.load(first.DATA/"frozen74.json")
    require(plan["parts"]["base"]==previous["parts"]["base"],"installed configuration drift")
    for key,value in previous["parts"]["gate"].items():
        if not key.endswith(".sh") and key!="bin/libggml-cpu.so.1":
            require(plan["parts"]["old"][key]==value,"changed non-CPU component")
    for label in ("old","large","warm","refcheck","largecheck","warmcheck"):
        expected=dict(S73_MODE=1,S73_PICK=1,S73_TRACE=1,S73_CHECK=0,S4_CORRECTION_ONLY=0,
                      S74_GATE=1,S74_TWO=0,S75_RESERVE=int(label not in ("old","refcheck")),
                      S75_WARM=int(label.startswith("warm")))
        if label.endswith("check"):
            expected["E52_CHECK"]=1
        require(plan["flags"][label]==expected,"different switches")
        for name,digest in plan["parts"]["old"].items():
            if not name.endswith(".sh"):
                require(plan["parts"][label][name]==digest,"mismatched libraries")
    executed=[p["tag"] for p in guard["periods"]]
    require(executed==list(PILOTS.values())+ORDER and len(guard["windows"])==len(executed)*2, "incomplete runs")
    require(all(x["draft"]==x["restores"]==3 and x["pruned"]>0 and
                x["client_exit"]==x["server_exit"]==0 for x in guard["periods"]),"exit or restore")
    before=first.load(first.DATA/"guard74.json")
    last=int(before["windows"][-1].split()[2])
    for i,tag in enumerate(executed):
        x,y=[s.split()for s in guard["windows"][2*i:2*i+2]]
        require(x[:2]==["begin",tag] and y[:2]==["end",tag] and last<=int(x[2])<int(y[2])
                and y[-1]=="0", "overlapping replicas")
        last=int(y[2])
    require(last-int(before["windows"][-1].split()[2])+before["build_through_exit_s"]==guard["combined_s"],
            "incorrect combined timer")


def choose(data,decision):
    runs,results,ratios={},{},{}
    for name,tag in PILOTS.items():
        runs[name],results[name]=read(data,tag,name,True)
    for key,phase in runs.items():
        diffs=[[i,k]for i,(a,b) in enumerate(zip(runs["old"]["all_rows"],phase["all_rows"],strict=True))
               for k in MATCH if a[k]!=b[k]]
        score=decision["scores"][key]
        rates=[v["code"]["median_decode_tokens_s"] for v in results[key]]
        ratio=min(a/b["code"]["median_decode_tokens_s"] for a,b in zip(rates,results["old"],strict=True))
        require(diffs==score["diffs"] and all(abs(a-b)<1e-8 for a,b in zip(rates,score["rate"],strict=True))
                and abs(score["ratio"]-ratio)<1e-8, "development decision")
        if not diffs and key!="old":
            ratios[key]=ratio
    require(ratios,"neither cache passed")
    choice="warm" if "large" not in ratios or ratios.get("warm",0)>1.01*ratios["large"] else "large"
    require(choice==decision["selected"], "wrong calibration winner")
    return choice,results


def audit(data=DATA):
    plan,decision,guard=[first.load(data/(file+"75.json")) for file in ("frozen","selection","guard")]
    validate_plan(data,plan,decision,guard)
    choice,pilots=choose(data,decision)
    arms={k:{} for k in ("base","old","new")}
    rows={k:[] for k in arms}
    for run in plan["runs"]:
        tag,g,name=run["tag"],run["group"],run["arm"]
        require(tag==f"y{g}x{name}" and run["learn"]=="L,L" and run["exposure"]==f"y{g:02},L",
                "wrong question order")
        arms[name][g],one=read(data,tag,choice if name=="new" else name)
        rows[name]+=one
    require(len({r["code"][0]["payload_sha256"]for r in arms["new"].values()})==3,"duplicate question")
    comparisons={a+"_to_"+b:first.prior.compare(arms,a,b) for a,b in
                 (("old","new"),("base","new"),("base","old"))}
    totals={}
    for side in ("old","new"):
        totals[side]=first.prior.aggregate(rows[side])
        for field in ("reads","prefill","decode","reread","hits"):
            totals[side][field]=sum(q["cache"][field] for q in rows[side])
        for field in ("prefill_bytes","decode_bytes"):
            totals[side][field]=sum(q[field] for q in rows[side])
    hits=sum(q["code"]["median_decode_tokens_s"]>=31 for q in rows["new"])
    passed=hits==3 and all(not pair["differences"] and pair["long_guard"]
                            for name,pair in comparisons.items() if name.endswith("_new"))
    return dict(choice=choice,pilots=pilots,details=rows,totals=totals,comparisons=comparisons,
                at_31=hits,passed=passed)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
