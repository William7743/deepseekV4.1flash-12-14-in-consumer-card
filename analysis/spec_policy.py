"""Audit verified progress and user-visible cost of the single-slot DSpark policy."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

from early_io import digest, sha
from pass_cost import period
from routed_flow import MATCH, cycle_budget, metrics, require, summarize, validate

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"measurements/spec-policy"
SYS=ROOT/"scripts"
sys.path.insert(0,str(SYS))
import fresh_compute_cases as development
import fresh_spec_cases as blind

ORDER=["j1xbase","j1xold","j1xnew","j2xnew","j2xold","j2xbase","j3xold","j3xnew","j3xbase"]
PILOTS=["verify73a","ref73a","cost73a","max73a"]
MODE={"verify":1,"cost":1,"old":0,"rank":0,"max":2}
KEYS="step mode built room issue kept p4 p5 premium reason draft_us verify_us ds_us ts_us df dn tf tn checked".split()


def sections(log):
    parts=re.split(r"S19 dispatch class=([01]) position_limit=\d+",log)
    require("D73 " not in parts[0],"unexpected decisions before dispatch")
    blocks=[]
    for role,text in zip(parts[1::2],parts[2::2],strict=True):
        if role=="1":
            blocks.append(text)
        else:
            require("D73 " not in text,"long path used the new controller")
    return blocks


def account(text,row,arm):
    """Reconcile every verification, including a one-token follow-up if present."""
    decisions=[{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
               for line in text.splitlines() if line.startswith("D73 ")]
    if arm=="base":
        require(not decisions,"instrumented installed profile")
        return {}
    mode=MODE[arm]
    steps=[tuple(map(int,s))for s in re.findall(r"PC64 width=(\d+) replay=(\d+) follow=(\d+)",text)]
    detail=[tuple(map(int,s))for s in re.findall(
        r"PC61 width=(\d+) rollback=(\d+) replay=(\d+) trim=(\d+) restore=(\d+) copied=(\d+)",text)]
    require(len(decisions)==len(detail)==sum(w>0 for w,_,_ in steps)>0,"missing acceptance records")
    require(len(steps)==row["events"]-1-row["accepted"],"pass accounting")
    require(sum(d["issue"]for d in decisions)==row["draft_tokens"] and
            sum(d["kept"]for d in decisions)==row["accepted"],"proposal accounting")
    j=0
    cursor=0
    trace=[]
    for k,(width,replay,follow) in enumerate(steps):
        require(not replay and not (follow and width),"replay or malformed correction")
        if not width:
            kept=0
            if follow:
                require(mode==0 and k>0 and steps[k-1][0]==5,"ineligible correction-only pass")
        else:
            w,rollback,rep,trim,restore,copied=detail[j]
            d=decisions[j]
            j+=1
            require(set(d)==set(KEYS) and d["step"]==j and d["mode"]==mode,"wrong controller")
            kept=d["kept"]
            require(0<=kept<=width==w==d["issue"]<=d["built"]<=5 and width<=d["room"]<=5 and
                    kept==width-rollback and not any([rep,trim,restore,copied]),"bad prefix or rollback")
            require(d["room"]==min(5,row["events"]-2-cursor),"wrong remaining-token cap")
            require(d["tn"]==kept+1 and d["tf"]<=d["tn"] and d["df"]<=d["dn"]<=d["built"]
                    and d["checked"]==((d["tf"]+d["df"]) if arm=="verify" else 0),"rank audit")
            require(d["ds_us"]<=d["draft_us"] and d["ts_us"]<=d["verify_us"],"clock attribution")
            require(0<=d["p5"]<=d["p4"]<=1000,"invalid prefix scores")
            if mode==0:
                require(d["reason"]==0,"unexpected active prefix controller")
            elif mode==1:
                require(d["reason"] in (1,2,4) and d["built"]==d["room"],"cost branch")
            elif mode==2:
                require(d["built"]==d["room"]==width and d["reason"] in (3,4),"full-width branch")
        end=cursor+kept+1
        require(end<row["events"],"accepted past output end")
        times=row["content_ns"]
        trace.append(dict(width=width,accepted=kept,delivered=end-cursor,
                          wall_us=(times[end]-times[cursor])/1e3))
        cursor=end
    require(cursor==row["events"]-1 and j==len(decisions),"missing delivered token")
    def total(k):
        return sum(d[k] for d in decisions)
    return dict(passes=len(steps),verified_blocks=j,correction_only=sum(c for _,_,c in steps),
                proposed=row["draft_tokens"],accepted=row["accepted"],
                accepted_fraction=row["accepted"]/row["draft_tokens"],
                delivered_per_pass=cursor/len(steps),
                issued_widths={w:sum(d["issue"]==w for d in decisions) for w in range(1,6)},
                drafted_before_clipping=total("built"),wasted_tail=total("built")-total("issue"),
                full_blocks=sum(d["kept"]==d["issue"]for d in decisions),
                fast_target=total("tf"),target=total("tn"),fast_draft=total("df"),draft=total("dn"),
                checked=total("checked"),target_sampler_ms=total("ts_us")/1000,
                draft_sampler_ms=total("ds_us")/1000,attempt_draft_ms=total("draft_us")/1000,
                attempt_verify_ms=total("verify_us")/1000,
                per_block_verify_ms=total("verify_us")/1000/j,
                per_block_draft_ms=total("draft_us")/1000/j,trace=trace)


def read(data,tag,arm,*,pilot=False,question_module=blind,prefix="j",case_group=None):
    path=data/tag
    coded=sections((path/"events.txt").read_text(encoding="utf8"))
    require(len(coded)==(2 if pilot else 1),"coding dispatch count")
    warm=period(path/"learn.jsonl")
    rows=period(path/"exposure.jsonl")
    groups=[3,2] if pilot else [int(tag[1]) if case_group is None else case_group]
    prefix="k" if pilot else prefix
    cap=4 if arm=="base" else 5
    n=1 if pilot else 2
    validate(warm,tag,"learn",groups[0],prefix=prefix,cap=cap,warmup_pairs=n)
    require(len(rows)==3*len(groups),"wrong exposure count")
    records=[]
    for j,g in enumerate(groups):
        # Validate the same two-step schedule with its original offsets checked.
        chunk=rows[j*3:j*3+3]
        shifted=[dict(r,trial=r["trial"]-2*j,epoch=r["epoch"]-2*j) for r in chunk]
        validate(shifted,tag,"exposure",g,prefix=prefix,cap=cap,warmup_pairs=n)
        q,x,y=chunk
        payload=(development if pilot else question_module).payload(q["workload"])
        require(q["events"]==128 and q["payload_sha256"]==digest(payload),"payload mismatch")
        stats=account(coded[j],q,arm)
        records.append(dict(tag=tag,profile=arm,workload=q["workload"],inputs=q["prompt_tokens"],
                 output=q["events"],code=metrics([q]),long=metrics([x,y]),return_s=y["through_body_ns"]/1e9,
                 accept=q["accepted"],draft=q["draft_tokens"],pass_cost=cycle_budget(q,cap),counters=stats))
    return dict(warm=warm,code=rows[::3],long=[x for j,x in enumerate(rows) if j%3],
                returns=rows[2::3],all_rows=rows),records


def compare(arms,left,right):
    common=sorted(set(arms[left])&set(arms[right]))
    require(common,"no paired groups")
    diffs=[]
    out=dict(groups=common)
    for phase in ("warm","code","long","returns"):
        pairs=[]
        for i in common:
            for a,b in zip(arms[left][i][phase],arms[right][i][phase],strict=True):
                fields=MATCH if phase=="code" else MATCH+("draft_tokens","accepted")
                bad=[k for k in fields if a[k]!=b[k]]
                if bad:diffs.append([phase,i,a["trial"],a["index"],bad])
                pairs.append((a,b))
        if any(d[0]==phase for d in diffs):
            out[phase]=dict(comparable=False,base=metrics([a for a,b in pairs]),new=metrics([b for a,b in pairs]))
        else:out[phase]=summarize(pairs)
    out["differences"]=diffs
    out["long_guard"]=(not any(d[0]!="code" for d in diffs) and
        out["long"]["new_minus_base"]["median_decode_tokens_s"]>=0 and
        out["returns"]["new_minus_base"]["median_through_body_s"]<=0)
    return out

def fixtures(data):
    with (data/"fixtures.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==150, "toy coverage")
    groups={}
    for r in rows:
        key=(r["seed"],int(r["length"]),int(r["output"]))
        groups.setdefault(key,[]).append(r)
        if key[1]>=4096:require(r["logged"]=="0","controller leaked across long boundary")
        if r["mode"]!="greedy" and key[1]<4096:
            require(int(r["logged"])==int(r["passes"])>0,"missing toy records")
    require(len(groups)==20,"unexpected fixture keys")
    for key,s in groups.items():
        require(len({(r["token_hash"],r["text_hash"])for r in s})==1,"changed toy outputs")
        require(len(s)==(3 if key[1] in (42,4110) else 8),"fixture block")
    return dict(streams=len(rows),checked=sum(int(r["audited"]) for r in rows))


def aggregate(records):
    metrics_sum={}
    for name in ("accepted","proposed","passes","fast_target","target","target_sampler_ms",
                 "draft_sampler_ms","fast_draft","draft","wasted_tail","correction_only",
                 "attempt_draft_ms","attempt_verify_ms","verified_blocks"):
        metrics_sum[name]=sum(r["counters"][name] for r in records)
    metrics_sum["fraction"]=metrics_sum["accepted"]/metrics_sum["proposed"]
    metrics_sum["progress"]=127*len(records)/metrics_sum["passes"]
    metrics_sum["ms_per_verified_block"]=metrics_sum["attempt_verify_ms"]/metrics_sum["verified_blocks"]
    return metrics_sum


def audit(data=DATA):
    plan,decision,guard=[json.loads((data/(file+"73.json")).read_text(encoding="utf8"))
                         for file in ("frozen","selection","guard")]
    require(plan["questions"]==sha(Path(blind.__file__)),"question source")
    bodies={k:[blind.payload(k)]for k in sorted(blind.CASES)}
    require(plan["request_file"]==hashlib.sha256(
        (json.dumps(bodies,indent=2,sort_keys=True)+"\n").encode()).hexdigest(),"request file")
    require(sha(data/"frozen73.json")==guard["plan"]==decision["plan"] and
            sha(data/"selection73.json")==guard["chosen"],"protocol identity")
    require([x["tag"] for x in plan["runs"]]==ORDER and plan["warmup_pairs"]==2,"precommitted plan")
    require(guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868 and guard["all_exited"]
            and not guard["service_active_before"] and not guard["service_active_after"]
            and 0<guard["build_through_exit_s"]<=guard["hard_cap_s"]<=900,"scope and cleanup")
    require("PASS checks=12006 masks=62 caps=30 peak_cases=10948"==guard["checks"],"unit coverage")
    for header in ("policy73.h","peak73.h","verify73.h","schedule73.h"):
        require(guard["source"][header]==sha(ROOT/"experiments/spec-policy"/header),"header changed")
    for arm in ("cost","max","rank","verify"):
        for key,value in plan["parts"]["old"].items():
            if not key.endswith(".sh"):require(plan["parts"][arm][key]==value,"different binaries")
    for arm,mode in MODE.items():
        flags=plan["flags"][arm]
        require(flags["S73_MODE"]==mode and flags["S73_TRACE"]==1 and
                flags["S73_PICK"]==int(arm!="old") and
                flags["S73_CHECK"]==int(arm=="verify") and
                flags["S4_CORRECTION_ONLY"]==int(mode==0),"configuration")
    runs=[r["tag"] for r in guard["periods"]]
    require(runs[:4]==PILOTS and runs[4:] in (ORDER,ORDER[:-1]),"actual run order")
    require(all(r["server_exit"]==r["client_exit"]==0 and r["draft"]==r["restores"]==3
                and r["pruned"]>0 for r in guard["periods"]),"restore counts or exit")
    require(len(runs)*2==len(guard["windows"]),"timing count")
    prev=0
    for i,tag in enumerate(runs):
        x,y=[s.split()for s in guard["windows"][2*i:2*i+2]]
        require(x[:2]==["begin",tag] and y[:2]==["end",tag] and
                prev<=int(x[2])<int(y[2]) and y[-1]=="0","process overlap")
        prev=int(y[2])
    dev={};calibration={}
    for arm in ("verify","old","cost","max"):
        tag=plan["dev"][arm]
        dev[arm],calibration[arm]=read(data,tag,arm,pilot=True)
    require(sum(r["counters"]["checked"]for r in calibration["verify"])>0,"no rank comparisons")
    ratios={}
    for arm,phase in dev.items():
        diffs=[[i,k]for i,(a,b)in enumerate(zip(dev["old"]["all_rows"],phase["all_rows"],strict=True))
               for k in MATCH if a[k]!=b[k]]
        ratio=min(a["code"]["median_decode_tokens_s"]/b["code"]["median_decode_tokens_s"]
                  for a,b in zip(calibration[arm],calibration["old"],strict=True))
        require(diffs==decision["scores"][arm]["diffs"] and
                abs(ratio-decision["scores"][arm]["ratio"])<1e-8,"pilot score")
        if arm in ("cost","max") and not diffs and ratio>=1:ratios[arm]=ratio
    if decision["scores"]["verify"]["diffs"]:ratios.pop("cost",None)
    choice="rank" if not ratios else (
        "max" if "cost" not in ratios or ratios.get("max",0)>1.015*ratios["cost"] else "cost")
    require(choice==decision["selected"],"selection changed")
    arms={k:{}for k in ("base","old","new")}
    details={k:[]for k in arms}
    for r in plan["runs"]:
        if r["tag"] not in runs:continue
        tag,group,arm=r["tag"],r["group"],r["arm"]
        require(tag==f"j{group}x{arm}" and r["learn"]=="L,L" and
                r["exposure"]==f"j{group:02},L","exposure sequence")
        pairs,recs=read(data,tag,choice if arm=="new" else arm)
        arms[arm][group]=pairs
        details[arm]+=recs
    require(len({v["code"][0]["payload_sha256"] for v in arms["new"].values()})==3,"duplicate case")
    comparisons={a+"_to_"+b:compare(arms,a,b) for a,b in
                 (("old","new"),("base","new"),("base","old"))}
    totals={k:aggregate(details[k]) for k in ("old","new")}
    n=sum(x["code"]["median_decode_tokens_s"]>=31 for x in details["new"])
    passed=(n==3 and len(arms["base"])==3 and all(not x["differences"] and x["long_guard"]
            for name,x in comparisons.items() if name.endswith("_new")))
    return dict(selection=choice,fixtures=fixtures(data),calibration=calibration,details=details,totals=totals,
                comparisons=comparisons,at_31=n,passed=passed)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
