"""Install in a private copy of the measured reserve75 stack."""
from pathlib import Path
import argparse
import hashlib
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from probe76 import instrument,replace

# Strict input pins for the previous stack, checked with LF line endings.
PINS={
    "device70.cuh": "e5ca8770290e976e248e1f0b1e75ade248b2476430516cc5e29bac1453eff666",
    "experts.mu": "ab8c53443b736d22913efdf5babed506ab91b9ec4197c6c4956ac0d37e921632",
    "ggml-cpu.c": "4255bde66685198239794c8e87bc55cd3cd333809e0078752a75a273b57b7dc8",
    "pc-kernel.h": "0a828cfbb5e8354fbbe1176df4155f4ce2a555598d1aaa3372a1e21f6ca3642c",
    "s31-shared.h": "d1e7289f39c2b02543c3d53f391c7fd29389304efddcd5a142d65b88c9d1935c",
    "s35-chain.h": "15824b972efc270ef3a19636e3d534d75531ced0d7382a0b6a66f27cbd6a5c50",
    "s47-sum.h": "436e3c6ab954f5e7ace4bbf0e7ec2ac6b90425e4da250863f735427dd03bcec2",
    "s52-finish.h": "e8f40737a97a4b5f9d4fe35d6b257cb23b5d583f07604947e25300be47e0610f",
    "tensor-q2.cuh": "e4efa2c2de838fbf6ca9c8eddc3f03dc53f9b1a77b5ddd9227d76148d664ae46",
    "twin32.cuh": "6e63dfc34709e30a8c1486517d64fead6e6edbc697b03467c833f4a10dfa50c6"
}


def checked(folder,name):
    p=folder/name
    if p.is_symlink() or not p.is_file() or folder.is_symlink():
        raise ValueError(f"need a private copy of {name}")
    b=p.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(b).hexdigest()!=PINS[name]:
        raise ValueError(f"unexpected source {name}")
    return b.decode()


def save(path,text):
    with path.with_suffix(path.suffix+".part76").open("xb") as out:
        out.write(text.encode("utf8"))
    path.with_suffix(path.suffix+".part76").replace(path)


def device(folder):
    q=checked(folder,"tensor-q2.cuh")
    g=checked(folder,"experts.mu")
    h=checked(folder,"device70.cuh")
    checked(folder,"twin32.cuh")
    if (folder/"route76.cuh").exists():raise FileExistsError("route76.cuh")
    q=replace(q,'float *y, const Batch &b) {','''float *y, const Batch &b, int dest76=-1) {
    const int logical76=dest76<0?(int)blockIdx.y:dest76;''')
    q=replace(q,"y[blockIdx.y * nr + tile","y[logical76 * nr + tile")
    q=replace(q,"y[blockIdx.y*nr+tile","y[logical76*nr+tile")
    g=replace(g,'#include "device70.cuh"','#include "route76.cuh"\n#include "device70.cuh"')
    g=replace(g,'    c70_report();','    report_gpu76();\n    c70_report();')
    g=replace(g,'    if (!s32_launch(d,nr,t,vector_count,out))','''    if (!(local70 && d==5120 && nr==2304 && pair76<20>(cache.routes,vector_count,out)) &&
        !s32_launch(d,nr,t,vector_count,out))''')
    h=replace(h,'    s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(','''    if(!pair76<9>(b.r,groups,cache.dout))
    s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(''')
    for name,value in {"experts.mu":g,"tensor-q2.cuh":q,"device70.cuh":h,
                       "route76.cuh":(HERE/"route76.cuh").read_text()}.items():
        save(folder/name,value)

def cpu(folder):
    for name in ("s35-chain.h","s47-sum.h","s52-finish.h","pc-kernel.h","s31-shared.h","ggml-cpu.c"):
        checked(folder,name)
    for file in ("tiny76.h","host76.h","panel76.h"):
        if (folder/file).exists():raise FileExistsError(file)
    instrument(folder)
    h=(folder/"s35-chain.h").read_text()
    c=(folder/"ggml-cpu.c").read_text()
    r=(folder/"s47-sum.h").read_text()
    c=replace(c,"    bool chain;","    bool chain, view_eligible;")
    h=replace(h,"} s35;",'} s35;\n#include "host76.h"')
    h=replace(h,"static bool s35_reset(const struct s4_tc_pair_state *pair,",
              "static bool s35_reset(const void *act,const struct s4_tc_pair_state *pair,")
    c=replace(c,"s35_reset(pair,dst,matrix_row_counts,matrix_rows)",
              "s35_reset(params->wdata,pair,dst,matrix_row_counts,matrix_rows)")
    h=replace(h,"    s35.cpu_rows+=total;",'''    init76(cols/6,pair->view_eligible,(const unsigned char*)act);
    s35.cpu_rows+=total;''')
    h=replace(h,"        s35_quant_row(p,glu,pos,s35.cpu_quant[pos]);",'''        s35_quant_row(p,glu,pos,s35.cpu_quant[pos]);
        if(g76.panels)panel76_pack(g76.down+pos,s35.cpu_quant[pos],9);''')
    h=replace(h,"            pc_many(tile,x,y,step,nb,b->count);",'''            if(g76.panels) {
                const struct panel76 *sources[6];
                for(int j=0;j<b->count;j++) {
                    int pos=b->slots[j];
                    sources[j]=proj==2 ? g76.down+pos : g76.inputs+pos/6;
                }
                panel76_many(tile,sources,y,step,nb,b->count);
            } else pc_many(tile,x,y,step,nb,b->count);''')
    h=replace(h,"if(s35.pending)s4_hybrid()->complete(s35.result,5120*4,6*5120*4);",
              "if(s35.pending)gather76((int)gate->ne[2]);")
    # s35_reset already walked every group and checked its count. If the
    # published dispatch is valid, peers need not rescan all 384 experts.
    c=replace(c,"        int experts[36], count=0;",'''        if(fused && s4_page_ptr[sizeof(s4_pages)+1] && g76.active && io_layer>=0 &&
           e20io.direct && io_layer==e20io.layer && src0->data==e20io.origin[0] &&
           pair->next_weights==e20io.origin[1]) {
            s35_process(params,pair,dst);
            goto s4_finish;
        }
        int experts[36], count=0;''')
    c=replace(c,"                pair.glu=cgraph->nodes[node_n+2];",'''                pair.view_eligible=s47_sum_ok(cgraph,node_n);
                pair.glu=cgraph->nodes[node_n+2];''')
    # No scale tensor, staged pages or shadow copies are allowed for this
    # exact path. All route producers have crossed the s35_process barrier.
    c=replace(c,'''                // This barrier ends the ordinary lifetime of the gate/up results.
                ggml_barrier(state->threadpool);''','''                // No peer reads gate/up after the producer barrier on this path.
                if(!g76.active || getenv("E35_VERIFY"))ggml_barrier(state->threadpool);''')
    c=replace(c,"                if (s47_sum_ok(cgraph,node_n)) {","                if (pair.view_eligible) {")
    r=replace(r,"            __m512 a=_mm512_load_ps(s35.result[id]+offset);",'''            const float *row=g76.mapped?g76.addresses[id]:s35.result[id];
            __m512 a=_mm512_loadu_ps(row+offset);''')
    r=replace(r,"        _mm512_store_ps(s47sum.answer[pos]+offset,v);",'''        if(g76.audit && g76.mapped) {
            __m512 ref=_mm512_setzero_ps();
            for(int e=0;e<6;e++) {
                int id=pos*6+e;
                __m512 product=_mm512_mul_round_ps(_mm512_load_ps(s35.result[id]+offset),
                    _mm512_set1_ps(w[id]),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
                ref=e?_mm512_add_ps(ref,product):product;
            }
            if(_mm512_cmpneq_epi32_mask(_mm512_castps_si512(ref),_mm512_castps_si512(v)))
                GGML_ABORT("V76 mapped result mismatch");
        }
        _mm512_store_ps(s47sum.answer[pos]+offset,v);''')
    r=replace(r,"    ggml_barrier(p->threadpool);\n    if (check) {",'''    ggml_barrier(p->threadpool);
    // Last possible mapped read precedes this barrier. The next graph
    // node still has the original release/publication barrier.
    if(!p->ith && g76.mapped) {
        g76.close();
        g76.mapped=0;
    }
    if (check) {''')
    c=replace(c,'static thread_ret_t ggml_graph_compute_thread(void * data) {',
              '#include "tiny76.h"\nstatic thread_ret_t ggml_graph_compute_thread(void * data) {')
    c=replace(c,"    struct s47_ticket ticket47 = {0};",'''    // Inspect the graph once. Restrict batching to multi-row target
    // verification, excluding draft, long history, and the prompt.
    bool small76=false;
    if(c70_on("S76_TINY") && !params.use_ref && e20io.is_short && e20io.is_short()) {
        for(int ix76=0;ix76<cgraph->n_nodes;++ix76) {
            const struct ggml_tensor *u=cgraph->nodes[ix76];
            if(u->op==GGML_OP_MUL_MAT_ID && u->src[0] && u->src[0]->ne[2]==384) {
                small76=(u->ne[2]>=2 && u->ne[2]<=6);
                break;
            }
        }
    }
    struct s47_ticket ticket47 = {0};''')
    c=replace(c,"        if ((s4_cont_mode & 2) && node->op == GGML_OP_CONT",'''        int step76=small76 ? tiny76(cgraph,node_n):0;
        if(step76>0) {
            run_tiny76(cgraph,node_n,step76,&params);
            n_fused=step76;
        } else if ((s4_cont_mode & 2) && node->op == GGML_OP_CONT''')
    for name,value in {"s35-chain.h":h,"s47-sum.h":r,"ggml-cpu.c":c}.items():
        save(folder/name,value)
    for name in ("host76.h","tiny76.h","panel76.h"):
        save(folder/name,(HERE/name).read_text())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("cpu","device"))
    parser.add_argument("path",type=Path)
    args=parser.parse_args()
    (cpu if args.part=="cpu" else device)(args.path)
