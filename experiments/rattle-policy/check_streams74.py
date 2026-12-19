"""Compare greedy tokens, block boundaries and observer decisions on toy weights."""
import argparse
import csv
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
FIX=HERE.parent/"pass-cost"
POLICIES={
    "previous":(1,1,0,0,0),
    "gate":(1,1,0,0,1),
    "gate_check":(1,1,1,0,1),
    "two":(1,1,0,0,2),
    "two_check":(1,1,1,0,2),
}


def must(ok,reason):
    if not ok:
        raise ValueError(reason)


class TestServer:
    def __init__(self, settings, ctx):
        self.settings=settings
        self.ctx=ctx

    def __getattr__(self,k):
        return getattr(subprocess,k)

    def Popen(self,args,**kw):
        args=list(args)
        args[args.index("--ctx-size")+1]=str(self.ctx)
        mode,fast,check,_,rule=self.settings
        kw["env"].update(S74_GATE=str(int(rule>0)),S74_TWO=str(int(rule==2)),
                         S73_MODE=str(mode),S73_PICK=str(fast),S73_CHECK=str(check),
                         S73_TRACE="1",E38_POLICY="3",E53_MIN="78")
        return subprocess.Popen(args,**kw)


def run(exe,src,dest,small=False):
    sys.path[:0]=[str(FIX),str(src/"gguf-py")]
    from make_fixture import generate
    module=importlib.util.spec_from_file_location("fixture",FIX/"check-streams.py")
    check=importlib.util.module_from_spec(module)
    module.loader.exec_module(check)
    rows=[]
    for seed in ([63071] if small else [63071,17319,8827]):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            generate(p/"t.gguf",seed=seed,kind="target",alphabet=8,shared_tail=True,context_length=8192)
            generate(p/"d.gguf",seed=seed,kind="draft",alphabet=8,context_length=8192)
            reference={}
            for mode in ("greedy",*POLICIES):
                parameters=POLICIES.get(mode,(0,0,0,0,0))
                alg,fast,verify,follow,rule=parameters
                log=p/(mode+".log")
                check.subprocess=TestServer(parameters,5120)
                with check.server(exe,p/"t.gguf",None if mode=="greedy" else p/"d.gguf",
                                  log,0,5,layout=1,lazy=1,follow=follow) as port:
                    cases=[(29,63),(57,22)] if small else [(29,63),(57,22),(78,60),(131,47),(256,65),(519,37)]
                    if not small and seed==63071:
                        cases.extend([(4110,16),(42,32)])
                    for n,tokens in cases:
                        begin=log.stat().st_size
                        r=check.tagged(port,seed,n,tokens,log,
                            "greedy" if mode=="greedy" else "follow5" if follow else "lazy5")
                        fragment=log.read_bytes()[begin:].decode("utf8","replace")
                        events=[{a:int(b) for a,b in re.findall(r"(\w+)=(\d+)",line)}
                                for line in fragment.splitlines() if line.startswith("D73 ")]
                        cuts=[{a:int(b) for a,b in re.findall(r"(\w+)=(\d+)",line)}
                              for line in fragment.splitlines() if line.startswith("D74 ")]
                        must(not cuts or (rule>0 and n<4096),"gate outside short requests")
                        for d in cuts:
                            step=events[d["step"]-1]
                            must(d["rule"]==rule and d["issue"]==step["issue"]<=d["prior"],"bad dispatch")
                        key=(n,tokens)
                        if mode=="greedy":
                            reference[key]=r[2:5]
                        must(reference[key]==r[2:5], (mode,seed,n,"text or ID drift"))
                        if mode=="greedy" or n>=4096:
                            must(not events,(mode,n,"unexpected path"))
                        else:
                            must(events,(mode,n,"no decisions"))
                            must(len(events)==r[7],(mode,n,"missing decisions",len(events),r[7]))
                            must(sum(e["issue"]for e in events)==r[5] and
                                 sum(e["kept"]for e in events)==r[6], (mode,n,"unbalanced acceptance"))
                            for i,e in enumerate(events,1):
                                must(e["step"]==i and e["mode"]==alg and
                                     0<=e["kept"]<=e["issue"]<=e["built"]<=5 and
                                     e["issue"]<=e["room"] and e["tn"]==1+e["kept"] and
                                     e["checked"]==verify*(e["tf"]+e["df"]), (mode,n,i,e))
                        observed=dict(seed=seed,mode=mode,length=n,output=tokens,token_hash=r[3],text_hash=r[4],
                                      lookups=len(cuts),clipped=sum(d["prior"]>d["issue"] for d in cuts),
                                      proposals=r[5],accepted=r[6],passes=r[7],logged=len(events),
                                      draft_fast=sum(e["df"]for e in events),
                                      target_fast=sum(e["tf"]for e in events),
                                      audited=sum(e["checked"]for e in events))
                        rows.append(observed)
                print("checked",seed,mode,len(rows),flush=True)
    must(sum(r["lookups"] for r in rows)>0,"new gate unused")
    must(sum(r["audited"]for r in rows)>0,"no fast path checks")
    with dest.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("exe","src","dest"):cli.add_argument(arg,type=Path)
    cli.add_argument("--small",action="store_true")
    options=cli.parse_args()
    run(options.exe.resolve(),options.src.resolve(),options.dest.resolve(),options.small)
