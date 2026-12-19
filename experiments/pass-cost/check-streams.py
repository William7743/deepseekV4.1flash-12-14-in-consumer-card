"""Exercise the local CPU server with generated weights. No rented device or real tokens."""
from pathlib import Path
import argparse
import csv
import hashlib
import http.client
import json
import os
import random
import re
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
import secrets
_KEY=secrets.token_hex(32)


def request(port, path, payload=None):
    c=http.client.HTTPConnection("127.0.0.1",port,timeout=45)
    try:
        c.request("GET" if payload is None else "POST",path,
                  None if payload is None else json.dumps(payload),
                  {"Content-Type":"application/json","Authorization":"Bearer "+_KEY})
        res=c.getresponse()
        data=res.read()
        if res.status!=200:
            raise ValueError((res.status,data[:160]))
        return data
    finally:
        c.close()


@contextmanager
def server(exe, target, draft, log, active, depth=4, limit=5, extra=None, layout=0, lazy=0, audit=1, follow=0):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    args=[str(Path(exe).resolve()),"--model",str(Path(target).resolve()),"--host","127.0.0.1",
          "--port",str(port),"--threads","1","--threads-batch","1","--parallel","1",
          "--ctx-size","1024","--batch-size","512","--ubatch-size","512","--no-ui","-lv","4",
          "--offline","--no-warmup","--gpu-layers","0","--flash-attn","on",
          "--cache-ram","0","--no-kv-offload","--threads-http","2"]
    if draft:
        args+=["--spec-type","draft-dspark","--spec-draft-model",str(Path(draft).resolve()),
               "--spec-draft-n-max",str(limit),"--spec-draft-sampling","greedy",
               "--spec-draft-p-min","0","--spec-draft-threads","1","--spec-draft-ngl","0"]
    if extra:args+=extra
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLAMA_","S4_","E49_","GGML_"))}
    env.update(LLAMA_API_KEY=_KEY,S4_LAYOUT_FOUR=str(layout),S4_MIXED_WORKLOAD="1",E49_ROLLBACK=str(depth),S4_SUFFIX_TRIM=str(active),S4_SUFFIX_AUDIT=str(audit),S4_LAZY_SAMPLER=str(lazy),S4_CORRECTION_ONLY=str(follow))
    with Path(log).open("xb") as out:
        p=subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,env=env,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for _ in range(300):
                if p.poll() is not None:
                    raise RuntimeError("server exited: "+str(p.returncode))
                try:
                    if json.loads(request(port,"/health")).get("status")=="ok":
                        break
                except (OSError,ValueError,http.client.HTTPException):
                    pass
                time.sleep(.05)
            else:
                raise RuntimeError("server did not reach ready")
            yield port
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(8)

# Fixed before the validation run. The pilot used different seed/length pairs.
SEEDS = (1407, 8099, 16127, 54331)
LENGTHS = (17, 73, 129, 133, 244, 517)
VARIANTS = {
    # (native suffix shortcut, physical depth, old prefill layout, conditional sampler copy)
    "replay4": (0, 4, 0, 0),
    "suffix4": (1, 4, 0, 0),
    "native5": (0, 5, 0, 0),
    "layout5": (0, 5, 1, 0),
    "lazy5": (0, 5, 1, 1),
    "follow4": (1, 4, 0, 1),
    "follow5": (0, 5, 1, 1),
}
MARK = re.compile(r"PC61 width=(\d+) rollback=(\d+) replay=(\d+) trim=(\d+) restore=(\d+) copied=(\d+)")
HEADER = ("seed","alphabet","length","arm","output_tokens","token_sha256","text_sha256",
          "generated_draft","accepted_draft","verification_entries","input_positions",
          "restores","replays","trimmed","sampler_copies","fully_rejected_5","partial_5",
          "rollback_1","rollback_2","rollback_3","rollback_4","rollback_5",
          "generation_batches","generation_positions","one_token_followups","ordinary_steps")


def check(condition, error):
    if not condition:
        raise ValueError(error)


def tagged(port, seed, length, count, log, arm):
    cursor = log.stat().st_size
    rng = random.Random(seed * 1009 + length)
    payload = dict(prompt=[rng.randrange(5,99) for _ in range(length)], n_predict=count,
                   temperature=0.0, seed=42, stream=True, return_tokens=True,
                   ignore_eos=True, cache_prompt=False)
    data = request(port, "/completion", payload)
    events = [json.loads(s[6:]) for s in data.splitlines()
              if s.startswith(b"data: ") and s[6:] != b"[DONE]"]
    check(len(events) >= 2 and events[-1]["stop"], "no final response")
    toks = [q for e in events for q in e.get("tokens",[])]
    text = "".join(e["content"] for e in events)
    stats = events[-1]["timings"]
    check(len(toks)==stats["predicted_n"]==count and stats["prompt_n"]==length
          and stats["cache_n"]==0, "invalid request counts")
    with log.open("rb") as f:
        f.seek(cursor)
        trace=f.read().decode("utf8","replace")
        records=[tuple(map(int,q)) for q in MARK.findall(trace)]
        batches=[tuple(map(int,q)) for q in re.findall(
            r"PC64 width=(\d+) replay=(\d+) follow=(\d+)",trace)]
    check(batches and all(not follow or (not replay and width==0)
                          for width,replay,follow in batches),"invalid follow-up")
    check([(a,b) for a,b,_ in batches if a] ==
          [(r[0],r[2]) for r in records], "batch history mismatch")
    if not arm.startswith("follow"):
        check(all(not q[2] for q in batches),"unexpected one-token follow-up")
    if arm.startswith("follow"):
        for i,(_,_,one) in enumerate(batches):
            if one:
                check(i>0 and batches[i-1][0]==5 and not batches[i-1][1],
                      "unexpected correction boundary")
    if arm=="greedy":
        check(not records, "unexpected speculation")
    else:
        check(bool(records), "no verification trace")
        check(sum(r[2] for r in records)==sum(r[4] for r in records), "incomplete replay")
        for width,undo,replay,trim,restore,copied in records:
            check(0<=undo<=width<=5 and not (trim and restore), "inconsistent counters")
            if restore:
                check(copied==1,"missing recovery sampler")
            if trim:
                check(arm in ("suffix4","follow4") and width==5 and 1<=undo<=4 and not replay,"bad trim")
            if arm in ("native5","layout5","lazy5","follow5"):
                check(not restore and not replay,"unexpected checkpoint")
            if arm in ("lazy5","follow5","follow4"):
                # The server always retains the sampler for prompts of 4,096 or more.
                check(copied==int(length>=4096 or (arm=="follow4" and width==5)),
                      "sampler copy decision")
            else:
                check(copied,"missing control copy")
    digest = hashlib.sha256(json.dumps(toks,separators=(",",":")).encode()).hexdigest()
    content = hashlib.sha256(text.encode()).hexdigest()
    return (length,arm,len(toks),digest,content,stats.get("draft_n",0),
            stats.get("draft_n_accepted",0),len(records),sum(r[0]+1 for r in records),
            *(sum(r[i] for r in records) for i in (4,2,3,5)),
            sum(a==b==5 for a,b,*_ in records),sum(a==5 and 1<=b<=4 for a,b,*_ in records),
            *(sum(a==5 and b==i for a,b,*_ in records) for i in range(1,6)),
            len(batches),sum(a+1 for a,_,_ in batches),sum(c for _,_,c in batches),
            sum(a==0 and not c for a,_,c in batches))


def compare(exe, out, count=96):
    from make_fixture import generate

    with Path(out).open("x",encoding="utf8",newline="") as f, tempfile.TemporaryDirectory() as d:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(HEADER)
        for seed in SEEDS:
            for alphabet in (4,8):
                stem = str(seed)+"-"+str(alphabet)
                target=Path(d)/(stem+"-target.gguf")
                draft=Path(d)/(stem+"-draft.gguf")
                generate(target,kind="target",seed=seed,alphabet=alphabet,shared_tail=True)
                generate(draft,kind="draft",seed=seed,alphabet=alphabet)
                for arm in ("greedy",*VARIANTS):
                    trim,depth,layout,lazy=VARIANTS.get(arm,(0,4,0,0))
                    log=Path(d)/(stem+"-"+arm+".log")
                    with server(exe,target,None if arm=="greedy" else draft,log,trim,
                                depth,layout=layout,lazy=lazy,follow=int(arm.startswith('follow'))) as port:
                        startup=log.read_text(errors="replace")
                        check(("layout 4, rollback 5" in startup)==bool(layout),"layout guard")
                        if arm!="greedy":
                            check("sample_from_anchor=true" in startup and
                                  re.search(r"n_rs_seq\s*=\s*"+str(depth)+r"\b",startup),
                                  "wrong draft or target depth")
                        for n in LENGTHS:
                            row=(seed,alphabet,*tagged(port,seed,n,count,log,arm))
                            check(len(row)==len(HEADER),"column count")
                            writer.writerow(row)
                            f.flush()
                    print(stem,arm,"ok",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("out",type=Path)
    flags=parser.parse_args()
    compare(flags.server,flags.out)
