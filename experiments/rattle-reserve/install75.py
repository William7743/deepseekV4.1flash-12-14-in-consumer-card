"""Overlay a request-scoped host cache on the same pinned compute build."""
from pathlib import Path
import hashlib
import argparse

HERE=Path(__file__).resolve().parent


def once(s, old, new):
    if s.count(old)!=1:
        raise ValueError("unexpected cache source around "+old[:40])
    return s.replace(old,new)


def install(src):
    ring=src/"s4-direct20.h"
    cfg=src/"s51-tail.h"
    extra=src/"reserve75.h"
    if src.is_symlink() or any(p.is_symlink() for p in (ring,cfg,extra)) or extra.exists():
        raise ValueError("use an unmodified private copy")
    for p,d in [(ring,"5e6377bad5217fcc6dbc5ecdfce74e60e63c56b2c6ee599196c847b28110356b"),
                (cfg,"93cc493b2110a0ce5952318948882353c9318fd50c613ee1a7386ee6ec8bd6c6")]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=d:
            raise ValueError("different input "+p.name)
    s=ring.read_text()
    s=once(s,"#define E20_SLOTS 3584","#define E20_SLOTS 6144")
    s=once(s,'#include "s51-tail.h"','''#include "reserve75.h"
_Static_assert(E20_SLOTS == S75_LIMIT,"cache bounds");
#include "s51-tail.h"''')
    s=once(s,"if(cap<108||cap>E20_SLOTS)return;", "if(cap<108||cap>3584)return;")
    s=once(s,"    if(!e20io.stamp){e20io.requests=0;return;}","""    const int active75=s75.enabled;
    s75_close();
    if(!e20io.stamp && !active75){e20io.requests=0;return;}""")
    s=once(s,"    madvise(e20io.arena,(size_t)e20io.cap*E20_UNIT,MADV_DONTNEED);",r"""    const long long begin75=e25_us();
    const int status75=madvise(e20io.arena,(size_t)(active75?s75.cap:e20io.cap)*E20_UNIT,MADV_DONTNEED);
    if(active75) {
        fprintf(stderr,"V75 cap=%d used=%d scans=%u ahead=%d ready=%d err=%d prepare_us=%lld release_us=%lld released=%d\n",
            s75.cap,s75.next,s75.scans,s75.ahead,s75.prepared,s75.error,
            s75.elapsed,e25_us()-begin75,status75==0);
        e20io.cap=e20io.reserved;
    }""")
    s=once(s,"    unsigned long long oldest=~0ULL;\n    for(int i=0;i<e20io.cap;i++){","""    unsigned long long oldest=~0ULL;
    const int unused75=s75_unused(e20io.cap);
    if(unused75>=0) {
        loc=unused75;
        if(e20io.slot[loc].time || e20io.slot[loc].epoch==e20io.epoch)abort();
        oldest=0;
    } else for(int i=0;i<e20io.cap;i++){""")
    t=cfg.read_text()
    t=once(t,"    if(limit<cap || limit>1920)limit=cap;",'''    if(limit<cap || limit>1920)limit=cap;
    const char *reserve=getenv("S75_RESERVE");
    if(s51.enabled && reserve && !strcmp(reserve,"1") && cap==1104 && limit==S75_BASE)
        limit=S75_LIMIT;''')
    t=once(t,"    e20io.cap=selected;",'''    if(s51.maximum==S75_LIMIT) {
        const int baseline=selected<S75_BASE?selected:S75_BASE;
        selected=s75_capacity(baseline,s51.maximum,high,hard,now);
        const char *warm=getenv("S75_WARM");
        s75_open(e20io.arena,selected,warm && !strcmp(warm,"1"));
    }
    e20io.cap=selected;''')
    t=once(t,"static void s51_reserve(void) {","static void s51_reserve(void) {\n    if(s75.enabled){e20io.cap=s75.cap;return;}")
    extra.write_bytes((HERE/"reserve75.h").read_bytes())
    for p,body in ((ring,s),(cfg,t)):
        tmp=p.with_suffix(".new")
        with tmp.open("xb") as f:
            f.write(body.encode())
        tmp.replace(p)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("src",type=Path)
    install(cli.parse_args().src)
