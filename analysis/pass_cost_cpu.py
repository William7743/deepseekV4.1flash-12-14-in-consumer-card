"""Recompute the CPU evidence. Synthetic state tests are excluded from model speed."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from routed_flow import require

ROOT = Path(__file__).resolve().parents[1] / "measurements" / "pass-cost"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def by_id(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    require(len(result) == len(rows), "duplicate row")
    return result


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def states(directory):
    four = read(directory/"four.csv")
    five = read(directory/"five.csv")
    require(len(four)==620 and len(five)==2150, "incomplete state matrix")
    by_id(four, ("case","prefix","undo"))
    by_id(five, ("case","prefix","undo","layout"))
    for group in (four,five):
        require({int(r["case"]) for r in group}==set(range(1,6)),"missing case")
    require(all(1<=int(r["undo"])<=4 and int(r["post_rows"])==16 and
                r["checked_full_rejection"]==r["checked_stacked_rejection"]=="1" for r in four),
            "incomplete four-position test")
    require(all(int(r[k])==0 for r in four for k in
                ("prefix_values_changed","post_values_changed","changed_suffix_values_changed",
                 "ref_greedy_changes")), "four-position mismatch")
    require(all(1<=int(r["undo"])<=5 and r["layout"] in ("0","1") and
                r["cross_4to5"]==r["cross_5to4"]=="1" and r["followup_rows"]=="8" and
                all(r[k]=="0" for k in ("poison_diff","pending_diff")) for r in five),
            "bad recovery or altered tail")
    stock = [r for r in five if r["layout"]=="0"]
    fixed = [r for r in five if r["layout"]=="1"]
    def keys(rows):
        return {(x["case"],x["prefix"],x["undo"]) for x in rows}
    require(keys(stock)==keys(fixed) and len(fixed)==1075,"layout pairing")
    require(all(r["snapshot_equal"]=="1" and r["prefill_diff"]==r["greedy_diff"]==
                r["kept_greedy"]=="0" for r in fixed), "incompatible layout")
    cases={(x["case"],x["prefix"]) for x in fixed}
    require(len(cases)==215,"missing prefix lengths")
    return dict(partial_cases=len(four),partial_followups=total(four,"post_rows"),
                partial_scores=257*total(four,"post_rows"),
                partial_replay_differences=total(four,"ref_values_changed"),
                partial_max_error=max(float(r["ref_max_abs"]) for r in four),
                layout_combinations=len(cases),
                stock_saved_state_differences=len({(r["case"],r["prefix"])
                    for r in stock if r["snapshot_equal"]!="1"}),
                layout_checks=len(fixed),layout_followups=total(fixed,"followup_rows"),
                layout_followup_differences=total(fixed,"followup_diff"),
                layout_max_error=max(float(r["max_abs"]) for r in fixed),
                layout_greedy_differences=total(fixed,"greedy_diff"))


def streams(rows):
    table = defaultdict(dict)
    for (seed,alphabet,length,arm),r in by_id(rows, ("seed","alphabet","length","arm")).items():
        table[arm][seed,alphabet,length]=r
        require(int(r["output_tokens"])==96 and int(r["generation_batches"])==
                95-int(r["accepted_draft"]), "token accounting")
        require(int(r["restores"])==int(r["replays"]), "incomplete replay")
        require(int(r["generation_positions"])==int(r["input_positions"])+
                int(r["one_token_followups"])+int(r["ordinary_steps"]), "unaccounted work")
    ref=table["greedy"]
    require(set(table)=={"greedy","replay4","suffix4","native5","layout5","lazy5","follow4","follow5"}
            and len(ref)==48, "incomplete comparison")
    result={}
    for arm,items in table.items():
        require(set(items)==set(ref),"prompt mismatch")
        for k,v in items.items():
            require(all(v[key]==ref[k][key] for key in ("token_sha256","text_sha256")),
                    "generated content changed")
        result[arm]={key:total(items.values(),key) for key in
                     ("generation_batches","generation_positions","verification_entries",
                      "restores","replays","trimmed","one_token_followups","sampler_copies")}
    require(all(table["follow5"][k]["generation_batches"]==table["replay4"][k]["generation_batches"]
                and table["follow5"][k]["one_token_followups"]==table["replay4"][k]["restores"]
                for k in ref), "correction accounting")
    return dict(rows=len(rows), unique_inputs=len(ref), work=result, fewer_positions=sum(
        int(table["follow5"][k]["generation_positions"]) < int(table["replay4"][k]["generation_positions"])
        for k in ref))


def micro(rows, team=False):
    groups=defaultdict(list)
    for r in rows:
        wc=int(r["width"])
        require(1<=wc<=6 and r["first"] in ("0","1"),"bad width or order")
        a,b=(int(r[k]) for k in ("baseline_ns","candidate_ns"))
        require(a>0 and b>0,"invalid duration")
        if team:
            require(int(r["workers"])==4 and int(r["matrices"])==16 and
                    int(r["bytes_each"])==3870720, "wrong projection size")
        k=(r["kernel"],wc,int(r["offset" if team else "stream"]))
        groups[k].append((int(r["rep"]),int(r["first"]),a/b))
    require(len(groups)==(24 if team else 36),"missing measured shape")
    compact={}
    for k,v in groups.items():
        require(sorted(r[0] for r in v)==list(range(len(v))) and
                2*sum(r[1] for r in v)==len(v),"missing or unbalanced repeats")
        label="team" if team else ("q8" if k[0]=="q8" else "q2")+("_stream" if k[2] else "_reuse")
        compact.setdefault(label,[]).append([a[2] for a in v])
    out={}
    for k,arr in compact.items():
        cells=list(map(median,arr))
        out[k]=dict(cell_count=len(cells),median_ratio=median(cells),
                    lowest_median=min(cells),highest_median=max(cells),
                    paired_wins=sum(v>1 for cell in arr for v in cell),pairs=sum(map(len,arr)))
    return out


def audit(data=ROOT):
    return dict(states=states(data/"states"), streams=streams(read(data/"states/streams.csv")),
                micro={k:micro(read(data/"micro"/(k+".csv")),k.startswith("team"))
                       for k in ("single","team-a","team-b")})


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
