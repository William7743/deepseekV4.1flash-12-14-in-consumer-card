"""Reconcile target passes, routed work and nested timing spans for the S4000."""
from pathlib import Path
import hashlib
import json
import re
import statistics

import rattle_policy as gate
import rattle_reserve as reserve
import spec_policy as prior
from routed_flow import MATCH, require
from early_io import sha
import fresh_verify_cases as cases

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"experiments/verification"
DATA=ROOT/"measurements/verification"
ORDER=[tag.replace("y","w",1) for tag in reserve.ORDER]
PILOTS=dict(meter="meter76a",audit="audit76a",host="host76a",pair="pair76a")
PHASES="route qb ab router mat attn hc norm shared other".split()
DETAIL="entry issue work join tail idle".split()
KEYS=set(PHASES+DETAIL+"w graph barriers wait groups single rows cuts pack batches layers nodes".split())


def graph_audit(text,label):
    """Join by pass markers. A short prefill tail may also be 4–6 positions."""
    graphs=gate.records(text,"P76")
    gpu=gate.records(text,"G76")
    if label=="base":
        require(not graphs and not gpu,"changed installed service")
        return {}
    active=label in ("host","pair","audit")
    paired=label in ("pair","audit")
    require(len(gpu)==int(active),"wrong number of device reports")
    for r in graphs:
        require(set(r)==KEYS and 1<=r["w"]<=6 and r["graph"]>0,"wrong graph fields")
        require(r["layers"]==(80 if r["w"]==1 else 40),"wrong number of routed nodes")
        require(0<sum(r[k] for k in PHASES)<=r["graph"],"overlapping node totals")
        require(0<r["wait"]<=r["graph"] and r["barriers"]>0 and r["nodes"]>0, "barrier intervals")
        require(sum(r[k] for k in DETAIL[:-1])<=r["route"] and r["idle"]<=r["work"],"nested spans")
        require(r["single"]<=r["groups"]<=r["rows"],"route group count")
        if r["w"]>1 and r["layers"]==40:
            require(r["rows"]<=r["w"]*40*6,"host positions")
            if active:
                require(r["cuts"]+r["rows"]==r["w"]*40*6 and
                        r["pack"]==r["w"]*40+r["rows"] and r["batches"]>0, "unaccounted rows")
            else:
                require(r["cuts"]==r["pack"]==r["batches"]==0,"modified control")
    leading,*chunks=re.split(r"(?m)(?=^PC64 width=)",text)
    require(chunks and graphs,"no target passes")
    decode=[]
    for segment in chunks:
        info=gate.records(segment,"PC64")
        rows=gate.records(segment,"P76")
        require(len(info)==len(rows)==1 and rows[0]["w"]==1+info[0]["width"],"pass boundary")
        require(not info[0]["replay"] and not info[0]["follow"],"unexpected corrective pass")
        sampler=gate.records(segment,"D73")
        if info[0]["width"]>0:
            require(len(sampler)==1 and rows[0]["graph"]<=1000*sampler[0]["verify_us"],
                    "graph exceeds enclosing verification time")
        decode.append(rows[0])
    require(len(graphs)==len(decode)+len(gate.records(leading,"P76")),"graph count")
    if active:
        g=gpu[0]
        require(g["borrowed"]==sum(q["cuts"] for q in graphs)>0, "device row mismatch")
        require(bool(g["checked"])==(label=="audit") and bool(g["pairs"])==paired and
                bool(g["launches"])==paired,"device pairing or check state")
        if label=="audit":
            counters=gate.records(text,"PC65")
            require(counters and all(k["checked"]==k["values"]>0 for k in counters),"CPU value check")
    return dict(prelude=len(graphs)-len(decode),steps=decode,device=gpu[0] if gpu else {})


def read(data,tag,label,pilot=False):
    original=label=="base"
    period,items=prior.read(data,tag,"base" if original else "cost",pilot=pilot,
                            question_module=cases,prefix="w")
    log=(data/tag/"events.txt").read_text(encoding="utf8")
    blocks=prior.sections(log)
    for key in ("P76","G76","D74","V75"):
        require(len(gate.records(log,key))==sum(len(gate.records(b,key))for b in blocks),
                "short work on long request")
    for item,text,payload in zip(items,blocks,period["code"],strict=True):
        item["profile"]=label
        item["gate"]=gate.gate_audit(text,0 if original else 1)
        item["cache"]=reserve.validate_cache(text,"base" if original else "warm",label=="audit")
        item["graphs"]=graph_audit(text,label)
        item["read_bytes"]=payload["decode_bytes"]
        item["stream_ms"]=(payload["content_ns"][-1]-payload["content_ns"][0])/1e6
        item["close_ms"]=(payload["total_ns"]-payload["content_ns"][-1])/1e6
        if not original:
            require(len(item["graphs"]["steps"])==item["counters"]["passes"],"missing graph")
    return period,items


def validate(data,plan,decision,guard):
    require(sha(data/"frozen76.json")==decision["plan"]==guard["plan"] and
            sha(data/"selection76.json")==guard["chosen"] and
            plan["previous"]==sha(reserve.DATA/"frozen75.json"),"changed manifest")
    require(sha(Path(cases.__file__))==plan["questions"],"question source")
    payloads={k:[cases.payload(k)]for k in sorted(cases.CASES)}
    b=(json.dumps(payloads,indent=2,sort_keys=True)+"\n").encode()
    require(hashlib.sha256(b).hexdigest()==plan["request_file"],"request source")
    require(plan["table"]==guard["table"]==gate.TABLE and
            guard["include"]==gate.load(gate.DATA/"guard74.json")["include"],"Rattle table")
    require(plan["dev"]==PILOTS and plan["warmup_pairs"]==2 and
            [p["tag"]for p in plan["runs"]]==ORDER,"order")
    previous=gate.load(reserve.DATA/"frozen75.json")
    require(plan["parts"]["base"]==previous["parts"]["base"] and plan["drivers"]==previous["drivers"],
            "external reference or client changed")
    for arm,flags in plan["flags"].items():
        optimized=arm in ("host","pair","audit")
        expected=dict(previous["flags"]["warm"], S76_CLOCK=1)
        if arm!="meter":
            expected.update(S76_PANEL=int(optimized),S76_VIEW=int(optimized),
                            S76_SYNC=int(optimized),S76_TINY=int(optimized),
                            S76_PAIR=int(arm in ("pair","audit")),S76_CHECK=int(arm=="audit"))
        if arm=="audit":expected.update(S4_PAIR_ROWS_CHECK=1,E52_CHECK=1)
        require(flags==expected,"incorrect switches")
    require(set(plan["flags"])=={"meter","audit","old","host","pair"},"incomplete switch records")
    for arm in ("host","pair","audit"):
        for k,v in plan["parts"]["old"].items():
            if not k.endswith(".sh"):require(plan["parts"][arm][k]==v,"library mismatch")
    for k,v in previous["parts"]["warm"].items():
        if k.endswith(".sh") or k in ("bin/libggml-cpu.so.1","tensor/libs4tensor.so"):continue
        require(v==plan["parts"]["old"][k],"unrelated library changed")
    for n in ("install76.py","probe76.py","probe76.h","host76.h","tiny76.h",
              "panel76.h","check_panel76.c","route76.cuh"):
        path=SRC/n
        content=path.read_bytes().replace(b"\r\n",b"\n")
        # The two authored inputs had one final CRLF in the lab archive.
        # The installer read the text and wrote LF in its build tree.
        if n in ("panel76.h","check_panel76.c"):
            require(content.endswith(b"\n"),"missing final newline")
            content=content[:-1]+b"\r\n"
        require(hashlib.sha256(content).hexdigest()==plan["source"][n],"input source mismatch "+n)
        if n.endswith((".h",".cuh")):
            require(sha(path)==guard["source"][n],"build header mismatch "+n)
    require(guard["all_exited"] and not guard["service_active_before"] and not guard["service_active_after"]
            and guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868,"cleanup")
    require(0<guard["main_s"]+guard["probe_s"]+guard["device_build_s"]==
            guard["build_through_exit_s"]<=guard["hard_cap_s"]<=900,"duration")
    require(guard["freeze_time"]<guard["selection_time"]<=guard["transfer_time"]
            <=int(guard["windows"][8].split()[2]),"holdout access order")
    order=[r["tag"] for r in guard["periods"]]
    require(order==list(PILOTS.values())+ORDER and len(order)*2==len(guard["windows"]),"incomplete periods")
    last=0
    for i,tag in enumerate(order):
        a,b=[v.split() for v in guard["windows"][2*i:2*i+2]]
        require(a[:2]==["begin",tag] and b[:2]==["end",tag] and
                last<=int(a[2])<int(b[2]) and b[-1]=="0","overlap or failure")
        last=int(b[2])
    require(all(x["draft"]==x["restores"]==3 and x["server_exit"]==x["client_exit"]==0
                and x["pruned"]>0 for x in guard["periods"]),"bad restore")
    tiles=(data/"tiles.txt").read_text(encoding="utf8").splitlines()
    require(sha(data/"tiles.txt")==guard["checks"] and len(tiles)==12 and
            all(re.fullmatch(r"rows=\d+ blocks=\d+ width=\d+ exact pc=[\d.]+ ms panel=[\d.]+ ms",s)
                for s in tiles),"CPU test")
    require({tuple(map(int,re.findall(r"=(\d+)",s)[:3]))for s in tiles}==
            {(rows,blocks,w)for rows,blocks in [(72,20),(160,9)] for w in range(1,7)},"shape coverage")


def choose(data,decision):
    runs,details,eligible={},{},{}
    for name,tag in PILOTS.items():
        runs[name],details[name]=read(data,tag,name,True)
    for name,run in runs.items():
        a,b=runs["meter"]["all_rows"],run["all_rows"]
        diffs=[[i,k]for i,(x,y)in enumerate(zip(a,b,strict=True)) for k in MATCH if x[k]!=y[k]]
        rate=[q["code"]["median_decode_tokens_s"] for q in details[name]]
        score=min(y/x["code"]["median_decode_tokens_s"]for x,y in zip(details["meter"],rate,strict=True))
        logged=decision["scores"][name]
        require(diffs==logged["diffs"] and abs(score-logged["ratio"])<1e-8 and
                all(abs(x-y)<1e-8 for x,y in zip(rate,logged["rate"],strict=True)),"pilot measurement")
        if name=="audit":require(not diffs,"audit drift")
        if name in ("host","pair") and not diffs:eligible[name]=score
    require(eligible,"no eligible candidate")
    pick="pair" if "host" not in eligible or eligible.get("pair",0)>1.01*eligible["host"] else "host"
    require(decision["selected"]==pick,"post-hoc selection")
    return pick,details


def aggregate(items):
    """One observation per pass. Report six-position work separately from the full mix."""
    rows=[s for q in items for s in q["graphs"]["steps"]]
    def describe(q):
        means={k+"_ms":statistics.mean(s[k] for s in q)/1e6
               for k in ["graph","wait",*PHASES,*DETAIL]}
        means.update({k:statistics.mean(s[k] for s in q)for k in
                      ("barriers","nodes","rows","groups","single","pack","cuts","batches")})
        return dict(n=len(q),**means)
    return dict(total=prior.aggregate(items),all=describe(rows),
                by_width={str(w):describe([r for r in rows if r["w"]==w])
                          for w in sorted({r["w"] for r in rows})},
                gpu_view=sum(s["cuts"]for s in rows),
                packed=sum(s["pack"]for s in rows),
                graph_ns=sum(s["graph"]for s in rows),
                routed_ns=sum(s["route"]for s in rows),
                read_bytes=sum(r["read_bytes"]for r in items))


def audit(data=DATA):
    plan,decision,guard=[gate.load(data/(k+"76.json")) for k in ("frozen","selection","guard")]
    validate(data,plan,decision,guard)
    pick,pilots=choose(data,decision)
    groups={k:{} for k in ("base","old","new")}
    details={k:[] for k in groups}
    for run in plan["runs"]:
        key,i,tag=run["arm"],run["group"],run["tag"]
        require(tag==f"w{i}x{key}" and run["learn"]=="L,L" and run["exposure"]==f"w{i:02},L","case schedule")
        groups[key][i],items=read(data,tag,pick if key=="new" else key)
        details[key]+=items
    require(len({g["code"][0]["payload_sha256"]for g in groups["new"].values()})==3,"duplicate prompts")
    comparisons={a+"_to_"+b:prior.compare(groups,a,b)for a,b in
                 (("base","new"),("old","new"),("base","old"))}
    totals={k:aggregate(details[k])for k in ("old","new")}
    reached=sum(x["code"]["median_decode_tokens_s"]>=31 for x in details["new"])
    passed=reached==3 and all(not p["differences"] and p["long_guard"]
                               for name,p in comparisons.items() if name.endswith("_new"))
    return dict(choice=pick,pilots=pilots,details=details,totals=totals,comparisons=comparisons,
                at_31=reached,passed=passed)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
