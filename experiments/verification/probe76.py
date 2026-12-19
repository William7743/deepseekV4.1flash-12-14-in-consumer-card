"""Optional short-graph timing. Only leader wait spans are sampled."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
def replace(s,a,b):
    if s.count(a)!=1:
        raise ValueError(a[:64])
    return s.replace(a,b)


def instrument(src):
    c=src/"ggml-cpu.c"
    h=src/"s35-chain.h"
    if (src/"probe76.h").exists() or any(f.is_symlink() for f in (src,c,h)):
        raise ValueError("use a separate, unmodified source tree")
    s=c.read_text()
    s=replace(s,"void ggml_barrier(struct ggml_threadpool * tp) {",'''#include "probe76.h"
void ggml_barrier(struct ggml_threadpool * tp) {''')
    i=s.index("void ggml_barrier(struct ggml_threadpool * tp) {")
    j=s.index("void ggml_threadpool_chunk_set",i)
    s=s[:i]+replace(s[i:j],"    #pragma omp barrier",'''    uint64_t wait76=vclock.active ? ns76() : 0;
    #pragma omp barrier
    if(wait76){vclock.waits+=ns76()-wait76;++vclock.visits;}''')+s[j:]
    s=replace(s,"    struct s47_ticket ticket47 = {0};",'''    if(!params.ith) {
        vclock=(struct timer76){0};
        if(c70_on("S76_CLOCK") && e20io.is_short && e20io.is_short()) {
            for (int z=0;z<cgraph->n_nodes;z++) {
                const struct ggml_tensor *a=cgraph->nodes[z];
                if(a->op==GGML_OP_MUL_MAT_ID && a->src[0] && a->src[0]->ne[2]==384) {
                    if(a->ne[2]>0 && a->ne[2]<=6) {
                        vclock.active=1;
                        vclock.width=(int)a->ne[2];
                        vclock.graph=ns76();
                    }
                    break;
                }
            }
        }
    }
    struct s47_ticket ticket47 = {0};''')
    s=replace(s,"        // TODO: move fused-op detection",'''        if (vclock.active) vclock.node=ns76();
        // TODO: move fused-op detection''')
    needle="""        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
    s=replace(s,needle,needle+'''
        if(vclock.active){
            int category=0;
            if(node->op==GGML_OP_MUL_MAT_ID)category=1;
            else if(node->op==GGML_OP_MUL_MAT && node->src[0]) {
                const char *w=node->src[0]->name;
                category=strstr(w,"attn_q_b.")?2:strstr(w,"attn_output_")?3:
                    strstr(w,"ffn_gate_inp.")?4:strstr(w,"_shexp.")?9:5;
            } else if(node->op==GGML_OP_FLASH_ATTN_EXT)category=6;
            else if(node->op==GGML_OP_DSV4_HC_PRE || node->op==GGML_OP_DSV4_HC_POST ||
                    node->op==GGML_OP_DSV4_HC_COMB)category=7;
            else if(node->op==GGML_OP_RMS_NORM)category=8;
            ++vclock.walked;
            vclock.sum[category]+=ns76()-vclock.node;
            ++vclock.count[category];
        }''')
    s=replace(s,'    // The graph can abort after the route', '''    if (vclock.active)report76();
    // The graph can abort after the route''')
    body=h.read_text()
    body=replace(body,"        GGML_ASSERT(!c70.pending);",'''        if(vclock.active){
            vclock.route_start=ns76();
            vclock.route_entry+=vclock.route_start-vclock.node;
            vclock.groups+=s35.count;
            vclock.rows+=s35.pc_host;
            for(int g=0;g<s35.count;g++)vclock.single+=s35.groups[g].count==1;
        }
        GGML_ASSERT(!c70.pending);''')
    body=replace(body,"        int q=atomic_fetch_add_explicit(&s35.take",'''        int q=atomic_fetch_add_explicit(&s35.take''')
    body=replace(body,"    for(;;){\n        int q=atomic_fetch_add_explicit(&s35.take",'''    if(vclock.active) {
        vclock.work_begin=ns76();
        vclock.route_issue+=vclock.work_begin-vclock.route_start;
    }
    for(;;){
        int q=atomic_fetch_add_explicit(&s35.take''')
    body=replace(body,"        while(!(z=atomic_load_explicit(&s35.published",'''        uint64_t start76=vclock.active?ns76():0;
        while(!(z=atomic_load_explicit(&s35.published''')
    body=replace(body,"        const int g=(z-1)/3,proj=(z-1)%3;",'''        if(start76)vclock.route_idle+=ns76()-start76;
        const int g=(z-1)/3,proj=(z-1)%3;''')
    body=replace(body,"    s40_park(p,pair->glu);",'''    if(vclock.active){
        vclock.work_end=ns76();
        vclock.route_work+=vclock.work_end-vclock.work_begin;
    }
    s40_park(p,pair->glu);''')
    body=replace(body,"    ggml_barrier(p->threadpool);\n    if(!p->ith && s52.enabled)",'''    if(vclock.active){vclock.joined=ns76();vclock.route_join+=vclock.joined-vclock.work_end;}
    ggml_barrier(p->threadpool);
    if(vclock.active)vclock.route_barrier+=ns76()-vclock.joined;
    if(!p->ith && s52.enabled)''')
    (src/"probe76.h").write_bytes((HERE/"probe76.h").read_bytes())
    c.write_bytes(s.encode())
    h.write_bytes(body.encode())


if __name__=="__main__":
    import sys
    instrument(Path(sys.argv[1]))
