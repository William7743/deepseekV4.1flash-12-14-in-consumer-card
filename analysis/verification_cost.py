"""Align observed verification passes, then separate work count and mean cost."""
import json
import statistics

import verification
import verify_waits
from routed_flow import require, summarize, metrics


def by_offset(item):
    offset=0
    starts={}
    for turn,graph in zip(item["counters"]["trace"],item["graphs"]["steps"],strict=True):
        require(graph["w"]==turn["width"]+1 and turn["accepted"]+1==turn["delivered"],"lost alignment")
        # Match the measured route workload as well as the generated offset.
        key=(offset,turn["width"],turn["accepted"],graph["groups"],graph["single"],graph["rows"])
        starts[key]=graph
        offset+=turn["delivered"]
    require(offset==127 and len(starts)==item["counters"]["passes"],"unbalanced stream")
    return starts


def compare_cost(report):
    require(not report["comparisons"]["old_to_new"]["differences"],"different work requests")
    pairs=[]
    cases=[]
    for old,new in zip(report["details"]["old"],report["details"]["new"],strict=True):
        require(old["workload"]==new["workload"],"wrong case")
        a,b=by_offset(old),by_offset(new)
        keys=sorted(a.keys()&b.keys())
        same=[(a[key],b[key])for key in keys]
        pairs.extend(same)
        s0,s1=old["stream_ms"],new["stream_ms"]
        p0,p1=len(a),len(b)
        # Symmetric two-factor decomposition of time = passes * ms per pass.
        unit=(s1/p1-s0/p0)*(p0+p1)/2
        count=(p1-p0)*(s0/p0+s1/p1)/2
        require(abs(unit+count-(s1-s0))<1e-7,"accounting")
        cases.append(dict(case=new["workload"],baseline_passes=p0,passes=p1,comparable=len(same),
                          ms_per_pass=s1/p1,needed_ms_per_pass=127000/(31*p1),
                          stream_delta_ms=s1-s0,count_effect_ms=count,unit_effect_ms=unit,
                          gap_to_31_ms=s1-127000/31,
                          completion_delta_ms=1000*(new["code"]["median_http_s"]-old["code"]["median_http_s"])))
    require(pairs,"no comparable steps")
    values={}
    for key in ("graph","route","join","wait","work","idle","barriers","nodes"):
        f=1 if key in ("barriers","nodes") else 1e6
        diffs=[(y[key]-x[key])/f for x,y in pairs]
        values[key]=dict(control=statistics.mean(x[key]/f for x,y in pairs),
                         candidate=statistics.mean(y[key]/f for x,y in pairs),
                         mean_difference=statistics.mean(diffs),
                         median_difference=statistics.median(diffs),
                         shorter=sum(d<0 for d in diffs))
    return dict(cases=cases,matched=len(pairs),means=values)


def fixed_profile():
    """Secondary descriptive view. The same active options span two binary builds."""
    code,restored,returns=[],[],[]
    arms=[]
    for module,role,profile in ((verification,"new","host"),(verify_waits,"old","old")):
        for tag in module.ORDER:
            if not tag.endswith(role):
                continue
            baseline=tag[:3]+"base"
            control,_=module.read(module.DATA,baseline,"base")
            chosen,_=module.read(module.DATA,tag,profile)
            for x,y in zip(control["all_rows"],chosen["all_rows"],strict=True):
                require(all(x[k]==y[k] for k in verification.MATCH),"mismatched response")
            for phase,buf in [("code",code),("long",restored),("returns",returns)]:
                buf.extend(zip(control[phase],chosen[phase],strict=True))
            arms.append(tag)
    require(len(code)==len(returns)==6 and len(restored)==12, "two three-question studies expected")
    require(len({y["payload_sha256"]for x,y in code})==6,"distinct holdouts")
    return dict(tags=arms,at_31=sum(metrics([y])["median_decode_tokens_s"]>=31
                                    for x,y in code),
                code=summarize(code),long=summarize(restored),returns=summarize(returns))


def audit():
    return {"verification":compare_cost(verification.audit()),
            "waits":compare_cost(verify_waits.audit()),"fixed_profile":fixed_profile()}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
