"""Recompute first-turn and long-return results, keeping the helper probe separate."""
import hashlib
import csv
import json
from pathlib import Path
import re
import sys

from pass_cost import generation, period
from routed_flow import MATCH, cycle_budget, metrics, require, summarize, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements/early-io"
SYS = ROOT / "scripts"


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(payload):
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def fields(text, prefix):
    lines = [s for s in text.splitlines() if s.startswith(prefix)]
    require(len(lines) == 1, f"expected one {prefix} event")
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", lines[0])}


def check_io(log, arm, proof=False):
    require(fields(log, "E20 ring ")["failed"] == 0, "ring failure")
    if arm == "base":
        require("S52 posted" not in log and "E68 " not in log, "base path")
        return {}
    aio = fields(log, "S52 posted")
    require(aio["posted"] == aio["done"] > 0 and aio["errors"] == aio["refused"] == 0
            and aio["compared"] == (24 if proof else 0), "incomplete AIO")
    frames = fields(log, "S51 frames")["frames"]
    out = dict(frames=frames, async_reads=aio["done"], empty_polls=aio["waits"],
               harvests=aio["batches"])
    if arm == "late":
        require("E68 " not in log and "E69 " not in log, "wrong read timing")
        return out
    early = fields(log, "E68 ")
    require(early["submitted"] == early["completed"] == early["consumed"] > 0 and
            early["submitted"] <= aio["done"] and early["fallback"] == early["rejected"] == 0
            and early["lookups"] >= early["matched"] >= early["plans"] >= early["windows"] > 0
            and early["lead_us"] > 0, "early completion accounting")
    out.update(early_reads=early["submitted"], early_windows=early["windows"],
               mean_lead_us=early["lead_us"]/early["submitted"], total_lead_us=early["lead_us"])
    if arm == "flow":
        helpers = fields(log, "E69 ")
        require(helpers["helpers"] == 6 and helpers["jobs"] == early["plans"], "helper count")
        out["join_us"] = helpers["wait_us"]
    else:
        require("E69 " not in log, "unexpected helpers")
    if proof:
        graphs = re.findall(r"ROUTE68 width=(\d+) before=(\d+) after=(\d+) mix=(\d+) gate=(\d+)", log)
        require(graphs and all(a < b < g and a < m < g for _, b, a, m, g in
                              (tuple(map(int, r)) for r in graphs)), "graph order audit")
        checks = re.findall(r"PC65 layers=(\d+) values=(\d+) checked=(\d+)", log)
        require(checks and all(int(n) == int(c) > 0 for _, n, c in checks), "unverified Q2")
        out["checked_values_lower_bound"] = int(checks[-1][2])
    return out


def compare(data=DATA, study=68):
    require(study in (68, 69), "unknown cohort")
    sys.path.insert(0, str(SYS))
    import fresh_early_cases as primary
    import fresh_helper_case as extra
    questions = primary if study == 68 else extra
    path = data / f"frozen{study}.json"
    plan = json.loads(path.read_text(encoding="utf8"))
    guard = json.loads((data / f"guard{study}.json").read_text(encoding="utf8"))
    require(sha(path) == guard["plan_sha256"] and sha(Path(questions.__file__)) == plan["questions"],
            "frozen sources changed")
    bodies = ({key: [primary.payload(key)] for key in primary.CASES} if study == 68 else
              {"q03": [extra.payload()]})
    request_file = (json.dumps(bodies, sort_keys=True, indent=2)+"\n").encode()
    require(hashlib.sha256(request_file).hexdigest() == plan["request_file"], "request file changed")
    require(guard["snapshot_bytes"] == 457320868 and guard["start_sha_matches"]
            and guard["elapsed_at_end_s"] <= 870 and plan["warmup_pairs"] == 2, "session guard")
    expected = (["q1xbase","q1xlate","q1xnew","q2xnew","q2xlate","q2xbase"] if study==68
                else ["r3xlate","r3xflow","r3xbase","r3xnew"])
    require([r["tag"] for r in plan["runs"]] == expected, "changed plan order")
    proof = "proof68a" if study == 68 else "dev68a"
    actual = [r["tag"] for r in guard["periods"]]
    require(actual == [proof] + expected or (study == 69 and actual == [proof] + expected[:-1]),
            "unplanned or incomplete sample")
    for r in guard["periods"]:
        require(r["restores"] == r["draft"] == 3 and
                r["server_exit"] == r["client_exit"] == 0 and r["pruned"] > 0, "restore or scorer")
    for f, v in plan["parts"]["late"].items():
        if f.endswith(".sh"):
            continue
        for arm in (["new"] if study==68 else ["new","flow"]):
            require(plan["parts"][arm][f] == v, "binary mismatch")
    arm_proof = "new" if study==68 else "flow"
    proof_data = check_io((data/proof/"events.txt").read_text(),arm_proof,True)
    samples = {}
    records = []
    for trial in plan["runs"]:
        t, a, group = trial["tag"], trial["arm"], trial["group"]
        if t not in actual:
            continue
        require(t == ("q" if study == 68 else "r")+str(group)+"x"+a and
                trial["profile"] == plan["profiles"][a], "wrong assignment")
        p = data / t
        log = (p/"events.txt").read_text()
        rows = [validate(period(p/(phase+".jsonl")), t, phase, group, cap=4 if a=="base" else 5,
                         prefix="q",warmup_pairs=2) for phase in ("learn","exposure")]
        warm, (q, x, y) = rows
        prompt = primary.payload(q["workload"]) if study == 68 else extra.payload()
        require(q["payload_sha256"] == digest(prompt) and q["events"] == 128, "wrong first request")
        io = check_io(log,a)
        if a != "base":
            io.update(generation(log,q))
        samples.setdefault(a,{})[group] = (warm,[q],[x,y],[y])
        records.append(dict(tag=t, input_tokens=q["prompt_tokens"], output_tokens=q["events"],
                            coding=metrics([q]), long=metrics([x,y]), return_s=y["through_body_ns"]/1e9,
                            decode_gb=q["decode_bytes"]/1e9, accepted=q["accepted"], draft=q["draft_tokens"],
                            budget=cycle_budget(q,4 if a=="base" else 5), io=io))
    comparisons = {}
    for left in ("base","late"):
        for right in samples:
            if right == "base" or left == right:
                continue
            pairs = {phase: [] for phase in ("warm","code","long","return")}
            diff = []
            for group in sorted(samples[left]):
                require(group in samples[right], "unpaired request")
                for j,phase in enumerate(pairs):
                    for x,y in zip(samples[left][group][j],samples[right][group][j],strict=True):
                        keys = MATCH if phase=="code" and left=="base" else MATCH+("accepted","draft_tokens")
                        mismatch = [k for k in keys if x[k]!=y[k]]
                        if mismatch:
                            diff.append((group,phase,x["index"],mismatch))
                        pairs[phase].append((x,y))
            section = {phase: summarize(v) for phase,v in pairs.items()}
            section["differences"] = diff
            for phase in pairs:
                if any(d[1] == phase for d in diff):
                    # Preserve raw observations. Never emit a speedup for different outputs.
                    section[phase] = dict(base=section[phase]["base"], new=section[phase]["new"],
                                          comparable=False)
            section["long_guard"] = (not any(d[1] in ("long","return","warm") for d in diff) and
                section["long"]["new_minus_base"]["median_decode_tokens_s"]>=0 and
                section["return"]["new_minus_base"]["median_through_body_s"]<=0)
            section["passes_all"] = not diff and section["long_guard"] and all(
                metrics([y])["median_decode_tokens_s"]>=31 for _,y in pairs["code"])
            comparisons[left+"_to_"+right] = section
    return dict(study=study, records=records, proof=proof_data, comparisons=comparisons)


def audit(data=DATA):
    final = json.loads((data / "completed68.json").read_text(encoding="utf8"))
    require(final["all_trials_exited"] and final["temporary_port_closed"] and
            final["snapshot_exact"] and not final["preceding_service_running"] and
            final["snapshot_bytes"] == 457320868 and
            0 < final["build_through_last_exit_s"] <= final["cap_s"] <= 900, "cleanup or duration")
    headers = ROOT / "experiments/early-io"
    sys.path.insert(0, str(headers))
    from helpers import helper_header
    for arch in ("kick68", "worker69", "graph"):
        for path, signature in final["sha256"][arch].items():
            if path in ("early68.h", "state68.h", "plan68.h", "cpu-only68.cuh", "route68.h", "submit69.h"):
                text = (headers / path).read_text(encoding="utf8")
                if arch == "worker69" and path == "early68.h":
                    text = helper_header(text)
                require(hashlib.sha256(text.encode()).hexdigest() == signature,
                        f"header changed in {arch}: {path}")
    with (data / "fixture.csv").open(newline="",encoding="utf8") as f:
        fixtures = list(csv.DictReader(f))
    require([(r["arm"], int(r["input"])) for r in fixtures] ==
            [(arm, size) for arm in ("greedy","follow5") for size in (77,4110,73,4084,4141,51)],
            "fixture coverage")
    require(all((int(r["short_graph_builds"]) > 0) == (int(r["input"]) < 4096) for r in fixtures),
            "short graph eligibility")
    cohorts = [compare(data, study) for study in (68,69)]
    prev = None
    for group in cohorts:
        sequence = final["orders"][str(group["study"])]
        require(len(sequence) == 2*len(group["records"]), "missing timestamps")
        for i,record in enumerate(group["records"]):
            enter,exit_ = (x.split() for x in sequence[i*2:i*2+2])
            require(enter[:2] == ["begin",record["tag"]] and exit_[:2] == ["end",record["tag"]]
                    and exit_[-1]=="0" and int(enter[2])<int(exit_[2])
                    and (prev is None or prev<=int(enter[2])), "execution order")
            prev = int(exit_[2])
    return cohorts


if __name__=="__main__":
    print(json.dumps(audit(), indent=2,allow_nan=False))
