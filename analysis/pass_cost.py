"""Compare first coding streams and long returns under the frozen S4000 protocol."""
import hashlib
import json
from pathlib import Path
import re

from routed_flow import MATCH, cycle_budget, metrics, require, summarize, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements" / "pass-cost"


def period(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def generation(log, row):
    """Reconcile server work with request-level counters, never group by an arbitrary gap."""
    parts = log.split("S19 dispatch class=1")
    require(len(parts) == 2, "expected one code request per fresh process")
    s = parts[1].split("S19 dispatch class=0", 1)[0]
    trace = [tuple(map(int, x)) for x in re.findall(
        r"PC64 width=(\d+) replay=(\d+) follow=(\d+)", s)]
    detail = [tuple(map(int, x)) for x in re.findall(
        r"PC61 width=(\d+) rollback=(\d+) replay=(\d+) trim=(\d+) restore=(\d+) copied=(\d+)", s)]
    require(bool(trace) and all(0 <= w <= 5 and 0 <= r <= 1 and 0 <= f <= 1
            and not (f and (w or r)) for w, r, f in trace), "bad generation events")
    require([(w, r) for w, r, _ in trace if w] == [(t[0], t[2]) for t in detail],
            "incomplete verification trace")
    learned = row["accepted"]
    require(len(trace) == row["completion_tokens"] - 1 - learned, "batch count mismatch")
    require(sum(w for w, r, _ in trace if not r) == row["draft_tokens"], "proposal mismatch")
    require(all(not replay and not restored and not copied and 0 <= drop <= w
                for w, drop, replay, _, restored, copied in detail), "unexpected restore, replay or copy")
    layers = [tuple(map(int,x)) for x in re.findall(
        r"PC65 layers=(\d+) values=(\d+) checked=(\d+)",s)]
    require(layers and layers[-1][0] >= 500 and all(c == 0 for _, _, c in layers),
            "timed kernel missing or in verification mode")
    return dict(calls=len(trace), total_target_positions=sum(w+1 for w, _, _ in trace),
                draft_inputs=sum(w for w, _, _ in trace), followups=sum(f for _, _, f in trace),
                width5=sum(w==5 for w, _, _ in trace), width4=sum(w==4 for w, _, _ in trace),
                rollbacks=sum(t[1]>0 for t in detail), replays=sum(t[2] for t in detail),
                sampler_copies=sum(t[5] for t in detail), q2_values_logged=layers[-1][1])


def pair(data, group, plan):
    answer = dict(warm=[], long=[], code=[], appendix=[], differences=[])
    for phase in ("learn", "exposure", "append"):
        if phase == "append" and not (group == 4 and plan["append"]):
            continue
        arms = []
        for arm in ("base", "new"):
            tag = f"p{group}x{arm}"
            values = period(data / tag / (phase + ".jsonl"))
            cap = 5 if arm == "new" and plan["mode"] == "width" else 4
            arms.append(validate(values, tag, phase, group, cap=cap, prefix="p",
                                 warmup_pairs=plan["warmup_pairs"]))
        for x,y in zip(*arms):
            code = x["workload"] == f"p{group:02d}"
            fields = MATCH if code and plan["mode"] == "width" else MATCH + ("draft_tokens","accepted")
            bad = [k for k in fields if x[k] != y[k]]
            if bad:
                answer["differences"].append(dict(task=group,phase=phase,trial=x["trial"],
                                                   index=x["index"],fields=bad))
            name = "warm" if phase == "learn" else "appendix" if phase == "append" else "code" if code else "long"
            answer[name].append((x,y))
    return answer


def compare(data=DATA):
    request_file = ROOT / "scripts/fresh_pass_cases.py"
    plan = json.loads((data / "frozen65.json").read_text(encoding="utf8"))
    require(hashlib.sha256(request_file.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            == plan["questions"], "workload digest")
    require(plan["mode"] in ("width","strict") and [r["tag"] for r in plan["runs"]] ==
            ["p1xbase","p1xnew","p2xnew","p2xbase","p3xnew","p3xbase","p4xbase","p4xnew"],
            "wrong plan")
    pairs = [pair(data,i,plan) for i in range(1,5)]
    differences = [e for p in pairs for e in p["differences"]]
    if differences:
        return dict(comparable=False, differences=differences, target_reached=False)
    streams=[p["code"][0] for p in pairs]
    require(len({x["payload_sha256"] for x,y in streams})==4,"repeated question")
    measured=[v for p in pairs for v in p["long"]]
    warms=[v for p in pairs for v in p["warm"]]
    history=summarize(measured)
    back=summarize([(x,y) for x,y in measured if x["index"]==2])
    ok=(history["new_minus_base"]["median_decode_tokens_s"]>=0
        and back["new_minus_base"]["median_through_body_s"]<=0)
    questions=[]
    for a,b in streams:
        log=(data/b["mode"]/"events.txt").read_text(encoding="utf8")
        questions.append(dict(name=b["workload"], input=a["prompt_tokens"], output=a["completion_tokens"],
                              base=metrics([a]),new=metrics([b]),batches=generation(log,b),
                              accepted=[a["accepted"], b["accepted"]],
                              proposed=[a["draft_tokens"], b["draft_tokens"]],
                              decode_gb=[a["decode_bytes"]/1e9,b["decode_bytes"]/1e9],
                              budget=cycle_budget(b,5 if plan["mode"]=="width" else 4)))
    n=sum(q["new"]["median_decode_tokens_s"] >= 31 for q in questions)
    return dict(comparable=True, count_at_31=n, long_guard=ok, target_reached=ok and n==4,
                code=summarize(streams),long=history,returns=back, warmup=summarize(warms),
                appendix={x["workload"]:summarize([(x,y)]) for x,y in pairs[-1]["appendix"]},
                questions=questions)


if __name__=="__main__":
    summary=compare()
    print(json.dumps(summary,indent=2,allow_nan=False))
    raise SystemExit(0 if summary["comparable"] else 1)
