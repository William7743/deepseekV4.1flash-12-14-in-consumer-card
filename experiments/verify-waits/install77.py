"""Opt-in completion and transfer changes on the measured verification tree."""
import argparse
from pathlib import Path
import hashlib

PINS={
    "device70.cuh": "36c7a49a44bc2ea91c9c4999e0913a9c5f4051ddd188d825a3e9baec033eaf61",
    "s35-chain.h": "08ed943fb0fc72e712ba43e2f949d48caae348736c67f5033268f869476e3c9e",
    "s52-finish.h": "e8f40737a97a4b5f9d4fe35d6b257cb23b5d583f07604947e25300be47e0610f",
    "s52-native.h": "5b529a0b75cfda98f53fd5f7c539ad4ea58d07589e78e0f707138e5aa2d04624"
}


def once(s,a,b):
    if s.count(a)!=1:
        raise ValueError(a[:66])
    return s.replace(a,b)


def load(root,name):
    p=root/name
    if root.is_symlink() or not p.is_file() or p.is_symlink():
        raise ValueError(name)
    raw=p.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError("unexpected input "+name)
    return raw.decode()


def write(root,name,text):
    p=root/name
    tmp=p.with_suffix(p.suffix+".new77")
    with tmp.open("xb") as out:
        out.write(text.encode())
    tmp.replace(p)


def cpu(root):
    s=load(root,"s35-chain.h")
    f=load(root,"s52-finish.h")
    n=load(root,"s52-native.h")
    n=once(n,"static void s52_status(void) {","""static struct {
    int enabled;
    unsigned long long probes, nonempty, completions;
} queue77;
static void s52_status(void) {""")
    n=once(n,"    GGML_ASSERT(!atomic_load(&s52.active));",r'''    GGML_ASSERT(!atomic_load(&s52.active));
    if(queue77.enabled && queue77.probes)
        fprintf(stderr,"I77 polls=%llu hit=%llu done=%llu\n",
                queue77.probes,queue77.nonempty,queue77.completions);
    queue77.probes=queue77.nonempty=queue77.completions=0;
    queue77.enabled=0;''')
    s=once(s,"    s35.cpu_rows+=total;",'''    queue77.enabled=s35.on70 && s52.enabled && !e68.gate && c70_on("S77_POLL");
    s35.cpu_rows+=total;''')
    f=once(f,"static void s52_collect(const struct ggml_compute_params *p,const struct ggml_tensor *glu) {",
           "static void harvest77(const struct ggml_compute_params *p,const struct ggml_tensor *glu,int eager) {")
    f=once(f,"        struct timespec wait={0,100000};","        struct timespec wait={0,eager?0:100000};")
    f=once(f,"        const long z=syscall(SYS_io_getevents,s52.ctx,1,32,events,&wait);",'''        const long z=syscall(SYS_io_getevents,s52.ctx,eager?0:1,32,events,&wait);
        if(eager) {
            ++queue77.probes;
            if(z>0){++queue77.nonempty;queue77.completions+=(unsigned long long)z;}
        }''')
    f=once(f,"        if(z==0)++s52.waits;", "        if(z==0 && !eager)++s52.waits;")
    f+="""
static void s52_collect(const struct ggml_compute_params *p,const struct ggml_tensor *glu) {
    harvest77(p,glu,0);
}
"""
    # One try per 32 already claimed tiles. There is no new read and no
    # blocking poll here. The old wait still drains the last pending events.
    s=once(s,"        int z;\n        if(s35.assist && !(q&3))",'''        int z;
        if(queue77.enabled && (q&31)==15)harvest77(p,pair->glu,1);
        if(s35.assist && !(q&3))''')
    for k,text in [("s35-chain.h",s),("s52-finish.h",f),("s52-native.h",n)]:write(root,k,text)


def device(root):
    s=load(root,"device70.cuh")
    s=once(s,"static int c70_layer=-1;","""static unsigned long long bytes77=0,checks77=0,copies77=0;
static int c70_layer=-1;""")
    s=once(s,"""    if(!pair76<9>(b.r,groups,cache.dout))
    s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(
        cache.weights,cache.dx,cache.dout,b);
    CK(musaGetLastError());""",r'''    // The gate and up rows remain intact. Put the down output beyond
    // their range, then return all rows in one ordered device-to-host copy.
    static_assert(max_batch>1100,"reserve scratch for direct readback checks");
    if(option("S77_DMA",0)==1 && !option("S76_PAIR",0) && s4_progress_graph()) {
        float *staged=cache.device_y+5120*900;
        size_t bytes=size_t(groups)*5120*sizeof(float);
        s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(
            cache.weights,cache.dx,staged,b);
        CK(musaGetLastError());
        CK(musaMemcpyAsync(cache.out,staged,bytes,musaMemcpyDeviceToHost,cache.st));
        ++copies77;
        bytes77+=bytes;
        if(option("S77_AUDIT",0)==1) {
            // Independent replay with the original mapped-store path.
            s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(
                cache.weights,cache.dx,cache.dout+5120*1000,b);
            CK(musaGetLastError());
            CK(musaStreamSynchronize(cache.st));
            if(std::memcmp(cache.out,cache.out+5120*1000,bytes))
                std::abort();
            checks77+=bytes;
        }
    } else {
        if(!pair76<9>(b.r,groups,cache.dout))
            s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(
                cache.weights,cache.dx,cache.dout,b);
        CK(musaGetLastError());
    }''')
    s=once(s,"static void c70_report() {",r'''static void c70_report() {
    if(copies77)std::fprintf(stderr,"M77 copies=%llu bytes=%llu checked=%llu\n",copies77,bytes77,checks77);
    copies77=bytes77=checks77=0;''')
    write(root,"device70.cuh",s)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=["cpu","device"])
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    (cpu if args.part=="cpu" else device)(args.root)
