"""Post-test sensitivity diagnostic. Never use an accepted count to make a decision.

Hold the logged prefix, width and estimated premium fixed. Veto the fifth
proposal when its raw survival falls below a cost hurdle. This is not a
throughput simulation. A shortened block can change the subsequent trajectory.
"""
import json
import re

from spec_policy import DATA, account, period, sections, require


def guard(p4,p5,premium,which):
    """Inputs are the rounded per-mille scores logged before verification."""
    require(0 <= p5 <= p4 <= 1000 and 0 <= premium < 1000, "invalid score")
    if which == "lower":
        reward = 1000 + 4*p4
    elif which == "upper":
        reward = 4000 + p4
    else:
        raise ValueError("select lower or upper")
    return 1000*p5 < premium*reward


def review(data=DATA):
    items = {}
    for tag in ("cost73a","j1xnew","j2xnew","j3xnew"):
        t=data/tag
        parts=sections((t/"events.txt").read_text(encoding="utf8"))
        requests=[r for r in period(t/"exposure.jsonl") if r["workload"]!="L"]
        for text,q in zip(parts,requests,strict=True):
            account(text,q,"cost")
            log=[{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
                 for line in text.splitlines() if line.startswith("D73 ")]
            rows=[r for r in log if r["issue"]==5]
            detail={"fifths":len(rows),"accepted":sum(r["kept"]==5 for r in rows)}
            for style in ("lower","upper"):
                block=[r for r in rows if guard(r["p4"],r["p5"],r["premium"],style)]
                detail[style]={"flagged":len(block),
                    "lost_full":sum(r["kept"]==5 for r in block),
                    "rejected_earlier":sum(r["kept"]<4 for r in block),
                    "rejected_fifth":sum(r["kept"]==4 for r in block)}
            items[q["workload"]]=detail
    return items


if __name__=="__main__":
    print(json.dumps(review(),indent=2))
