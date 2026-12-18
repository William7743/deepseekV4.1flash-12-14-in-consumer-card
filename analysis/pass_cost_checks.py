"""Check the screen, server counters, restore evidence and budget for pass-cost."""
import hashlib
import json
import re
from statistics import median

from pass_cost import DATA, compare, period
from routed_flow import MATCH, metrics, require


def same(a, b, drafts=False):
    keys = MATCH + (("accepted", "draft_tokens") if drafts or a["workload"]=="L" else ())
    return [k for k in keys if a[k]!=b[k]]


def stats(x):
    return metrics([x])["median_decode_tokens_s"]


def file_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def development(data=DATA):
    prior=period(data/"control65a/exposure.jsonl")
    require([v["workload"]for v in prior]==["u02","L","L","d09","L","L"],"development order")
    result={}
    decision=[]
    for tag,name in (("fixed65a","five65"),("smart65a","auto65"),("nofollow65a","raw65")):
        rows=period(data/tag/"exposure.jsonl")
        require(len(rows)==len(prior),"screen count")
        errors=[(i,same(a,b)) for i,(a,b) in enumerate(zip(prior,rows)) if same(a,b)]
        rates=[stats(rows[i]) if not same(prior[i],rows[i]) else None for i in (0,3)]
        result[tag]={"mismatches": errors,"eligible":not errors,"rates":rates}
        if not errors:
            floor=min(stats(rows[i])/stats(prior[i]) for i in (0,3))
            decision.append((floor,-sum(1/r for r in rates),name))
            result[tag]["min_ratio"]=floor
    require(bool(decision),"no matched candidate")
    return {"control":[stats(prior[i]) for i in (0,3)],
            "screen":result, "chosen":max(decision)[2]}


def receipt(data=DATA):
    plan=json.loads((data/"frozen65.json").read_text())
    signed=json.loads((data/"post65.json").read_text())
    require(signed["plan"]==file_hash(data/"frozen65.json"),"plan digest")
    require(signed["original_live_profile"] and signed["same_session"] and
            (signed["session_tokens"],signed["session_bytes"])==(132270,457320868),"original session")
    require(plan["candidate"]==development(data)["chosen"],"screening decision")
    analysis=compare(data)
    require(analysis["comparable"],"paired measurements failed")
    rows=signed["periods"]
    require([v["tag"] for v in rows]==[x["tag"]for x in plan["runs"]],"order")
    for run,r in zip(plan["runs"],rows):
        expected=plan["warmup_pairs"]+1+2*bool(run["append"])
        require(expected==r["target_restores"]==r["draft_restores"] and r["clean_shutdown"],
                "incomplete restore")
        if run["arm"]=="new":
            counts=analysis["questions"][run["group"]-1]["batches"]
            require(all(r["active"][k]==v for k,v in counts.items()),"server count mismatch")
        else:
            require(not r["active"],"unexpected control instrumentation")
    proof=(data/"proof65a/events.txt").read_text()
    values=[tuple(map(int,v)) for v in re.findall(
        r"PC65 layers=(\d+) values=(\d+) checked=(\d+)",proof)]
    require(values and all(n==c and c>0 for _,n,c in values) and
            values[-1][2]==signed["in_model"]["checked_outputs"], "Q2 verification")
    depth=json.loads((data/"depth-checks65.json").read_text())
    require(depth["identical_libraries"] and depth["only_setting"]=="E49_ROLLBACK" and
            depth["probe"]==file_hash(data/"probe65.json") and depth["session_exact"] and
            depth["original_profile"] and depth["restores"]==4,"depth check")
    require(0<signed["elapsed"]["wall_s"]<depth["wall_s"]<=1500,"wall clock budget")
    diagnostic=[]
    for phase,n in (("learn",6),("exposure",3)):
        control=period(data/"smart65a"/(phase+".jsonl"))[:n]
        trial=period(data/"depth65a"/(phase+".jsonl"))
        require(len(control)==len(trial)==n and all(not same(a,b,True)
                for a,b in zip(control,trial)),"unmatched diagnostic")
        if phase=="exposure":
            for arm in (control,trial):
                diagnostic.append({"coding_rate":stats(arm[0]),
                    "long_median_rate":median(stats(r) for r in arm[1:]),
                    "return_s":arm[-1]["through_body_ns"]/1e9})
    return {"restores":sum(x["target_restores"]for x in rows),
            "paired_responses":sum(plan["warmup_pairs"]*2+3+
                                    2*bool(r["append"]) for r in plan["runs"] if r["arm"]=="new"),
            "generation_batches":sum(r["active"].get("calls",0)for r in rows),
            "followups":sum(r["active"].get("followups",0)for r in rows),
            "depth_5_vs_4":diagnostic, "elapsed_s":depth["wall_s"],
            "development":development(data)}


if __name__=="__main__":
    print(json.dumps(receipt(),indent=2,allow_nan=False))
