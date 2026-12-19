"""Check the Rattle generator, all logged decisions and the matched S4000 streams."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

import spec_policy as prior
from routed_flow import MATCH, require
from early_io import sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements/rattle-policy"
SRC = ROOT / "experiments/rattle-policy"
sys.path.insert(0, str(SRC))
from install74 import check_table, header
import fresh_rattle_cases as cases

TABLE = "0c7d7b5b44511d351ea17b12750f00ffa8e4835f5ddf72c9177e4b43d3674650"
REV = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
ORDER = "z1xbase z1xold z1xnew z2xnew z2xbase z2xold z3xold z3xnew z3xbase".split()
PILOTS = dict(verify="verify74a", old="ref74a", gate="gate74a", two="two74a")
RULE = dict(base=0, old=0, gate=1, two=2, verify=2)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_compiler(data, plan, guard):
    root = data / "compiler"
    result = load(root/"compiler74.json")
    require(result["toolchain"] == REV and result["exit_code"] == 0 and
            result["uncompiled"] == 0 and result["bytes"] == 121121 and
            result["stage"] == "reference/stage0/stage0.sh --unproved", "compiler configuration")
    require(plan["rattle"] == result["source"] and len(plan["rattle"]) == 4 and
            all(sha(SRC/k)==v for k,v in result["source"].items()), "Rattle sources")
    log = (root/"rt2.txt").read_text(encoding="utf8")
    skipped = [line for line in log.splitlines() if line.startswith("skipped ")]
    require(result["skipped_core"] == len(skipped) and all(" core::" in s for s in skipped)
            and "0 functions aren't compiled" in log and "names: policy" in log, "unexpected compiler gap")
    require("7 declaration(s) admitted, 0 rejected, 0 with holes" in
            (root/"proof.txt").read_text(encoding="utf8") and
            "1 declaration(s) admitted, 0 rejected, 0 with holes" in
            (root/"compiled.txt").read_text(encoding="utf8"), "backend checks missing")
    require("6 declaration(s) admitted, 0 rejected, 0 with holes" in
            (root/"guard-final.txt").read_text(encoding="utf8"), "incomplete arithmetic checks")
    require("TacticRefused: in `exact_keep`" in (root/"negative.txt").read_text(encoding="utf8"),
            "missing negative control")
    binary = (root/"threshold.bin").read_bytes()
    require(check_table(binary) == guard["table"] == result["table"] == plan["table"] == TABLE,
            "table identity")
    require(hashlib.sha256(header(binary)).hexdigest() == guard["include"], "embedded table changed")
    for k in ("rattle74.h","check74.cpp","install74.py"):
        require(sha(SRC/k)==plan["source"][k], "installer or bridge changed")
    require(guard["source"]["rattle74.h"] == sha(SRC/"rattle74.h"), "unmatched controller")
    for k in ("schedule73.h","verify73.h","peak73.h","policy73.h"):
        require(guard["source"][k] == sha(SRC.parent/"spec-policy"/k), "previous policy changed")
    return result


def records(text, tag):
    return [{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
            for line in text.splitlines() if line.startswith(tag+" ")]


def gate_audit(text, rule):
    prior_steps = records(text,"D73")
    gates = records(text,"D74")
    keys = "step rule prior p3 price4 cut5 cut4 issue".split()
    require(all(set(d)==set(keys) for d in gates), "gate fields")
    require(not gates if not rule else len(gates)>0, "unexpected gate activity")
    expected_steps = {d["step"] for d in prior_steps if rule and d["reason"]==1 and d["issue"]>=4}
    ids = [d["step"] for d in gates]
    require(ids == sorted(set(ids)) and expected_steps.issubset(ids), "missing or duplicate gate")
    counts = dict(lookups=0, seen5=0, cut5=0, seen4=0, cut4=0, clipped=0, removed=0,
                  accepted_to_cap=0, rejected_before_cap=0)
    for gate in gates:
        i = gate["step"]
        require(0<i<=len(prior_steps), "orphan decision")
        step = prior_steps[i-1]
        require(i==step["step"] and gate["rule"]==rule and step["reason"]==1 and
                4<=gate["prior"]<=step["built"]<=5 and
                0<=step["p5"]<=step["p4"]<=gate["p3"]<=1000 and
                40<=gate["price4"]<=160 and 40<=step["premium"]<=160, "illegal gate input")
        w = gate["prior"]
        counts["lookups"] += 1
        for k in (5,4):
            trial = w==k and (k==5 or rule==2)
            cut = gate[f"cut{k}"]
            if not trial:
                require(cut==0, "gate evaluated outside domain")
                continue
            counts[f"seen{k}"] += 1
            price = step["premium"] if k==5 else gate["price4"]
            reach = step["p4"] if k==5 else gate["p3"]
            scaled = price*((k-1)*1000+reach)
            require((cut-1)*1000 < scaled <= cut*1000, "invalid logged threshold")
            if step[f"p{k}"]*1000 < scaled:
                counts[f"cut{k}"] += 1
                w -= 1
        require(w==gate["issue"]==step["issue"] and w<=step["room"], "wrong prefix issued")
        if w < gate["prior"]:
            counts["clipped"] += 1
            counts["removed"] += gate["prior"]-w
            counts["accepted_to_cap" if step["kept"]==w else "rejected_before_cap"] += 1
    return counts


def read(data,tag,arm,pilot=False):
    mode = arm if arm in ("verify","base") else "cost"
    period, details = prior.read(data,tag,mode,pilot=pilot,question_module=cases,prefix="z")
    log = (data/tag/"events.txt").read_text(encoding="utf8")
    blocks = prior.sections(log)
    require(len(records(log,"D74")) == sum(len(records(b,"D74")) for b in blocks), "gate in long mode")
    for row, block in zip(details,blocks,strict=True):
        row["profile"] = arm
        row["gate"] = gate_audit(block,RULE[arm])
    return period,details


def fixture_audit(data):
    with (data/"fixtures.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    groups = {}
    for r in rows:
        key = (int(r["seed"]), int(r["length"]), int(r["output"]))
        groups.setdefault(key, []).append(r)
        if key[1]>=4096 or r["mode"] in ("previous","greedy"):
            require(int(r["lookups"])==0, "unexpected fixture gate")
        if r["mode"]!="greedy" and key[1]<4096:
            require(int(r["logged"])==int(r["passes"])>0, "fixture step count")
        if not r["mode"].endswith("_check"):
            require(int(r["audited"])==0, "audit outside fixture verification")
        require(0<=int(r["clipped"])<=int(r["lookups"]), "fixture clipping")
    require(len(groups)==20 and len(rows)==120,"incomplete fixtures")
    for case in groups.values():
        require(len(case)==6 and {r["mode"] for r in case}==
                {"previous","greedy","gate","two","gate_check","two_check"}, "fixture comparison")
        require(len({(r["token_hash"],r["text_hash"]) for r in case})==1, "fixture drift")
    return dict(streams=len(rows), **{k:sum(int(r[k]) for r in rows) for k in ("audited","lookups","clipped")})


def protocol(data, plan, selection, guard):
    require(sha(Path(cases.__file__))==plan["questions"], "prompt set changed")
    payloads = {k:[cases.payload(k)] for k in sorted(cases.CASES)}
    require(hashlib.sha256((json.dumps(payloads,indent=2,sort_keys=True)+"\n").encode()).hexdigest()
            ==plan["request_file"], "request file changed")
    require(sha(data/"frozen74.json")==guard["plan"]==selection["plan"] and
            sha(data/"selection74.json")==guard["chosen"], "manifest identity")
    require(plan["dev"]==PILOTS and plan["warmup_pairs"]==2 and
            [x["tag"] for x in plan["runs"]]==ORDER, "frozen schedule")
    require(guard["snapshot_exact"] and guard["snapshot_bytes"]==457320868 and guard["all_exited"]
            and not guard["service_active_before"] and not guard["service_active_after"]
            and 0<guard["build_through_exit_s"]<=guard["hard_cap_s"]<=990 and guard["initial_cap_s"]==870,"scope and cleanup")
    require(guard["checks"]=="PASS cells=121121 decisions=924242","native checks")
    for label in PILOTS:
        flags = plan["flags"][label]
        require(flags==dict(S73_MODE=1,S73_PICK=1,S73_TRACE=1,S73_CHECK=int(label=="verify"),
                    S4_CORRECTION_ONLY=0,S74_GATE=int(RULE[label]>0),S74_TWO=int(RULE[label]==2)),
                "controller settings")
        for key,v in plan["parts"]["old"].items():
            if not key.endswith(".sh"):
                require(plan["parts"][label][key]==v, "different binaries")
    runs = [r["tag"] for r in guard["periods"]]
    require(runs==list(PILOTS.values())+ORDER, "incomplete run")
    require(all(int(r["server_exit"])==int(r["client_exit"])==0 and r["draft"]==r["restores"]==3
                and r["pruned"]>0 for r in guard["periods"]), "restore or process status")
    require(len(guard["windows"])==2*len(runs),"wrong time records")
    last = 0
    for i, tag in enumerate(runs):
        x,y = [s.split() for s in guard["windows"][2*i:2*i+2]]
        require(x[:2]==["begin",tag] and y[:2]==["end",tag] and last<=int(x[2])<int(y[2])
                and y[-1]=="0", "overlapping servers")
        last = int(y[2])


def choose(data, selection):
    runs, details, eligible = {},{},{}
    for label,tag in PILOTS.items():
        runs[label],details[label] = read(data,tag,label,True)
    require(sum(r["counters"]["checked"] for r in details["verify"])>0, "no audited decisions")
    for label,period in runs.items():
        diffs = [[i,k] for i,(a,b) in enumerate(zip(runs["old"]["all_rows"],period["all_rows"],strict=True))
                 for k in MATCH if a[k]!=b[k]]
        rates = [x["code"]["median_decode_tokens_s"] for x in details[label]]
        ratio = min(r/q["code"]["median_decode_tokens_s"] for r,q in zip(rates,details["old"],strict=True))
        score = selection["scores"][label]
        require(diffs==score["diffs"] and abs(score["ratio"]-ratio)<1e-8 and
                all(abs(x-y)<1e-8 for x,y in zip(rates,score["rate"],strict=True)), "pilot score")
        if label=="verify":
            require(not diffs,"audit output mismatch")
        if label in ("gate","two") and not diffs:
            eligible[label] = ratio
    require(eligible,"no eligible gate")
    best = "two" if "gate" not in eligible or eligible.get("two",0)>1.01*eligible["gate"] else "gate"
    require(best==selection["selected"],"pilot selection changed")
    return best,details


def audit(data=DATA):
    plan,selection,guard = [load(data/(file+"74.json")) for file in ("frozen","selection","guard")]
    protocol(data,plan,selection,guard)
    compiler = check_compiler(data,plan,guard)
    choice, pilots = choose(data,selection)
    arms = {k:{} for k in ("base","old","new")}
    details = {k:[] for k in arms}
    for r in plan["runs"]:
        tag,g,label = r["tag"],r["group"],r["arm"]
        require(tag==f"z{g}x{label}" and r["learn"]=="L,L" and r["exposure"]==f"z{g:02},L",
                "order or workload")
        arms[label][g],one = read(data,tag,choice if label=="new" else label)
        details[label] += one
    require(len({p["code"][0]["payload_sha256"] for p in arms["new"].values()})==3, "repeated case")
    comparisons = {a+"_to_"+b:prior.compare(arms,a,b) for a,b in
                   (("old","new"),("base","new"),("base","old"))}
    totals = {k:prior.aggregate(details[k]) for k in ("old","new")}
    lookups = {k:sum(q["gate"][k] for q in details["new"]) for k in details["new"][0]["gate"]}
    hits = sum(q["code"]["median_decode_tokens_s"]>=31 for q in details["new"])
    passed = hits==3 and all(not pair["differences"] and pair["long_guard"]
                              for name,pair in comparisons.items() if name.endswith("_new"))
    return dict(choice=choice,compiler=compiler,fixtures=fixture_audit(data),pilots=pilots,details=details,
                totals=totals,gate=lookups,comparisons=comparisons,at_31=hits,passed=passed)


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
