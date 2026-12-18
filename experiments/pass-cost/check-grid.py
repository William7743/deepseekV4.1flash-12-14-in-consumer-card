"""Reproduce the CPU-only rollback cases in a new directory."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import tempfile

from make_fixture import generate


CASES = [(64,128,20261218,0), (128,128,8521,51), (64,64,18371,73),
         (128,32,946,97), (256,128,4098,123)]


def run(out, binary, fixture, salt, config, counts, env):
    body = subprocess.check_output([str(binary.resolve()), str(fixture), str(salt)],
                                   text=True, env=env)
    rows = list(csv.DictReader(body.splitlines()))
    if len(rows) != counts:
        raise ValueError("missing state checks")
    out.extend(dict(config, **r) for r in rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_state",type=Path)
    parser.add_argument("check_layout",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ)
    env.pop("S4_LAYOUT_FOUR",None)
    short, extended=[],[]
    with tempfile.TemporaryDirectory() as work:
        for case,(size,window,seed,salt) in enumerate(CASES,1):
            meta=dict(case=case,size=size,window=window,seed=seed,salt=salt)
            tiny=Path(work)/f"tiny-{case}.gguf"
            tail=Path(work)/f"tail-{case}.gguf"
            generate(tiny,seed=seed,size=size,window=window)
            generate(tail,seed=seed,size=size,window=window,shared_tail=True)
            run(short,args.check_state,tiny,salt,meta,124,env)
            for mode in ("0","1"):
                run(extended,args.check_layout,tail,salt,meta,215,
                    dict(env,S4_LAYOUT_FOUR=mode))
            print("case",case,"passed",flush=True)
    for name,rows in (("four",short),("five",extended)):
        with (args.output/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    main()
