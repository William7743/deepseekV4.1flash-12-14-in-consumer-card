#pragma once
#include <linux/futex.h>
#include <sys/syscall.h>
#include <limits.h>
// Only one active CPU graph per process. The graph leader publishes a
// complete route table before the existing assignment barrier. Down rows
// are private until the graph has consumed both gate and up.
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include "s44-pack.h"
enum { s35_chunks=32, s35_max=36 };
struct s35_group {
    _Alignas(64) atomic_int dependencies;
    int expert, count, slots[6];
};
static struct {
    _Alignas(64) atomic_int io;
    _Alignas(64) atomic_int put;
    _Alignas(64) atomic_int take;
    _Alignas(64) atomic_int prepare;
    _Alignas(64) atomic_int next_position;
    _Alignas(64) atomic_int pending_quant;
    int assist, park, defer, pack, audit;
    _Alignas(64) atomic_int published[3*s35_max];
    struct s35_group groups[s35_max];
    _Alignas(64) float result[s35_max][5120];
    _Alignas(64) unsigned char cpu_quant[s35_max][292*9];
    _Alignas(64) unsigned char gpu_quant[s35_max][292*9];
    int ids[s35_max], count, active, pending, valid;
    unsigned long long calls, checked, cpu_rows, gpu_rows, fallback;
} s35;

static bool s35_pattern(const struct ggml_cgraph *g,int i) {
    if (!getenv("E35_CHAIN") || !getenv("S4_MIXED_WORKLOAD") || !getenv("S19_RESIDENT_ONLY") ||
        !getenv("S4_MANY") || getenv("S4_SPLIT_SHADOW") || getenv("S4_GROUP_VERIFY") ||
        i+3>=g->n_nodes || !g->use_counts) return false;
    const struct ggml_tensor *gate=g->nodes[i],*up=g->nodes[i+1],*glu=g->nodes[i+2],*down=g->nodes[i+3];
    const struct ggml_tensor *w=down->src[0];
    const int t=(int)gate->ne[2];
    if (t<2 || t>6 || glu->op!=GGML_OP_GLU || glu->src[0]!=gate || glu->src[1]!=up ||
        glu->src[2] || glu->type!=GGML_TYPE_F32 || !ggml_are_same_shape(glu,gate) ||
        !ggml_is_contiguous(glu) || down->op!=GGML_OP_MUL_MAT_ID || !w || w->type!=GGML_TYPE_Q2_K ||
        w->ne[0]!=2304 || w->ne[1]!=5120 || w->ne[2]!=384 || w->ne[3]!=1 ||
        w->nb[2]!=E20_MATRIX || !w->buffer || strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped") ||
        !ggml_is_contiguous(w) || !strstr(w->name,".ffn_down_exps.weight") ||
        down->src[1]!=glu || down->src[2]!=gate->src[2] || down->src[3] ||
        down->type!=GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
        down->ne[0]!=5120 || down->ne[1]!=6 || down->ne[2]!=t || down->ne[3]!=1 ||
        !(down->flags&GGML_TENSOR_FLAG_COMPUTE)) return false;
    const enum ggml_glu_op op=ggml_get_glu_op(glu);
    if (op!=GGML_GLU_OP_SWIGLU && op!=GGML_GLU_OP_SWIGLU_CLAMP) return false;
    for (int p=i;p<i+4;p++) {
        const struct ggml_tensor *a=g->nodes[p];
        if (p<i+3 && (ggml_node_get_use_count(g,p)!=1 || (a->flags&GGML_TENSOR_FLAG_OUTPUT)))return false;
        if (!(a->flags&GGML_TENSOR_FLAG_COMPUTE)) return false;
        if (p!=i+2 && (ggml_get_src_scale(a,0)||ggml_get_src_scale(a,1)))return false;
    }
    return true;
}
static bool s35_reset(const struct s4_tc_pair_state *pair,const struct ggml_tensor *gate,
                      const int64_t *counts,const struct mmid_row_mapping *map) {
    if (!pair->glu || !pair->active || !e20io.direct ||
        (!e20io.is_short() && !getenv("E35_LONG")) || pair->down->src[0]->data!=e20io.origin[2] ||
        e20io.origin[0]!=gate->src[0]->data || e20io.origin[1]!=pair->next_weights) return false;
    const int cols=(int)gate->ne[2]*6;
    const struct ggml_tensor *ids=gate->src[2];
    int n=0,total=0;
    for (int j=0;j<cols;j++) {
        int32_t e;
        memcpy(&e,(const char*)ids->data+(j%6)*ids->nb[0]+(j/6)*ids->nb[1],4);
        if(e<0 || e>=384)return false;
        s35.ids[j]=pair->chosen[j]?e:-1;
    }
    for (int e=0;e<384;e++) if(counts[e]){
        if(n>=s35_max || counts[e]>6)return false;
        struct s35_group *b=&s35.groups[n++];
        b->expert=e; b->count=(int)counts[e];
        for(int a=0;a<b->count;a++) {
            struct mmid_row_mapping m=map[e*cols+a];
            b->slots[a]=m.i1+6*m.i2;
        }
        total+=b->count;
        atomic_store_explicit(&b->dependencies,0,memory_order_relaxed);
    }
    for(int i=0;i<n*3;i++) atomic_store_explicit(&s35.published[i],0,memory_order_relaxed);
    atomic_store_explicit(&s35.io,0,memory_order_relaxed);
    atomic_store_explicit(&s35.put,0,memory_order_relaxed);
    atomic_store_explicit(&s35.take,0,memory_order_relaxed);
    s35.count=n; s35.pending=0; s35.valid=1;
    s35.pack=getenv("E44_PACK")!=NULL;
    s35.audit=getenv("E44_VERIFY")!=NULL;
    s35.assist=getenv("E36_HELP")!=NULL;
    const char *park=getenv("E40_PARK");
    s35.park=park?atoi(park):0;
    const char *defer=getenv("E40_DEFER");
    s35.defer=defer?atoi(defer):0;
    atomic_store_explicit(&s35.prepare,0,memory_order_relaxed);
    atomic_store_explicit(&s35.next_position,0,memory_order_relaxed);
    atomic_store_explicit(&s35.pending_quant,cols,memory_order_relaxed);
    s35.cpu_rows+=total; s35.gpu_rows+=cols-total;
    return true;
}
static inline void s35_quant_row(const struct ggml_compute_params *params,
        const struct ggml_tensor *glu,int slot,unsigned char *dst) {
    struct ggml_compute_params p=*params;
    p.ith=0;p.nth=1;p.wdata=NULL;p.wsize=0;
    struct ggml_tensor gate=*glu->src[0],up=*glu->src[1],q=*glu;
    _Alignas(64) float tmp[2304];
    gate.data=(float *)gate.data+slot*2304;
    up.data=(float *)up.data+slot*2304;
    q.src[0]=&gate; q.src[1]=&up; q.data=tmp;
    for(int z=1;z<4;z++){
        gate.ne[z]=up.ne[z]=q.ne[z]=1;
        gate.nb[z]=up.nb[z]=q.nb[z]=2304*sizeof(float);
    }
    ggml_compute_forward_glu(&p,&q);
    if(s35.pack){
        s44_pack(tmp,dst,2304);
        if (s35.audit) {
            _Alignas(64) unsigned char ref[292*9]={0};
            type_traits_cpu[GGML_TYPE_Q8_K].from_float(tmp,ref,2304);
            if (memcmp(ref,dst,sizeof(ref)))GGML_ABORT("S44 Q8_K mismatch");
        }
    }else type_traits_cpu[GGML_TYPE_Q8_K].from_float(tmp,dst,2304);
}
static inline void s35_post(int group,int proj) {
    int i=atomic_fetch_add_explicit(&s35.put,1,memory_order_relaxed);
    atomic_store_explicit(&s35.published[i],group*3+proj+1,memory_order_release);
}
// The down matrix and every chunk of both inputs are required. A release
// sequence carries all three producers to the worker completing the group.
static inline void s35_mark(const struct ggml_compute_params *p,
                            const struct ggml_tensor *glu,int g) {
    struct s35_group *b=&s35.groups[g];
    if(atomic_fetch_add_explicit(&b->dependencies,1,memory_order_acq_rel)!=2*s35_chunks)return;
    for(int j=0;j<b->count;j++){
        int pos=b->slots[j];
        s35_quant_row(p,glu,pos,s35.cpu_quant[pos]);
    }
    s35_post(g,2);
}
// A worker waiting for its next CPU tile may quantize a GPU-owned row.
// The leader publishes only after its stream has finished writing both inputs.
static inline void s36_assist(const struct ggml_compute_params *p,const struct ggml_tensor *glu) {
    if (atomic_load_explicit(&s35.prepare,memory_order_acquire)!=1)return;
    const int end=(int)glu->ne[2]*6;
    for(;;){
        const int j=atomic_fetch_add_explicit(&s35.next_position,1,memory_order_relaxed);
        if (j>=end) {
            atomic_store_explicit(&s35.prepare,-1,memory_order_release);
            break;
        }
        if (s35.ids[j]>=0)s35_quant_row(p,glu,j,s35.gpu_quant[j]);
        else memset(s35.gpu_quant[j],0,sizeof(s35.gpu_quant[j]));
        atomic_fetch_sub_explicit(&s35.pending_quant,1,memory_order_acq_rel);
    }
}
// 0 = the device is still computing, 2 = at least one worker is
// waiting, 1 = the input rows are readable, -1 = all rows have owners.
// The original graph barrier separates successive uses of the same word.
static inline void s40_wake(void) {
    _Static_assert(sizeof(atomic_int)==4,"futex word must be 32 bits");
    if(atomic_exchange_explicit(&s35.prepare,1,memory_order_acq_rel)==2)
        (void)syscall(SYS_futex,&s35.prepare,FUTEX_WAKE_PRIVATE,INT_MAX,NULL,NULL,0);
}
static inline void s40_park(const struct ggml_compute_params *p,const struct ggml_tensor *glu) {
    if(!s35.assist || !p->ith || !s35.park)return;
    for(;;) {
        int state=atomic_load_explicit(&s35.prepare,memory_order_acquire);
        if(state<0)return;
        if(state==1){s36_assist(p,glu);return;}
        if(s35.park==2){_mm_pause();continue;}
        if(state==0) {
            int empty=0;
            if(!atomic_compare_exchange_strong_explicit(&s35.prepare,&empty,2,
                    memory_order_acq_rel,memory_order_acquire))continue;
        }
        const struct timespec wait={0,1000000};
        (void)syscall(SYS_futex,&s35.prepare,FUTEX_WAIT_PRIVATE,2,&wait,NULL,0);
    }
}
static void s35_launch_gpu(const struct ggml_compute_params *p,struct s4_tc_pair_state *pair) {
    struct ggml_tensor *up=pair->up,*down=pair->down;
    // Returning the original gate/up assignments releases their stream and
    // mutex. No CPU job references a GPU-owned destination.
    s4_hybrid()->complete(up->data,up->nb[1],up->nb[2]);
    const int t=(int)down->ne[2];
    if(s35.assist) {
        s40_wake();
        s36_assist(p,pair->glu);
        while(atomic_load_explicit(&s35.pending_quant,memory_order_acquire))_mm_pause();
    } else for(int j=0;j<t*6;j++){
        if(s35.ids[j]>=0)s35_quant_row(p,pair->glu,j,s35.gpu_quant[j]);
        else memset(s35.gpu_quant[j],0,sizeof(s35.gpu_quant[j]));
    }
    struct s4_pages *pages=NULL;
    unsigned char selected[s35_max]={0};
    const struct ggml_tensor *w=down->src[0];
    s4_hybrid()->submit(w->name,w->data,s35.gpu_quant,s35.ids,2304,5120,6,t,
                        &s35.pending,&pages,selected,NULL,s35.result,0);
    if (pages) {
        for(int i=0;i<pages->count;i++)
            memcpy(pages->stage+(size_t)i*pages->bytes,pages->src[i],pages->bytes);
        s35.valid=0;
    }
    for(int j=0;j<t*6;j++)if((s35.ids[j]>=0)!=(selected[j]!=0))s35.valid=0;
    if(!s35.pending)s35.valid=0;
}
static void s35_process(const struct ggml_compute_params *p, struct s4_tc_pair_state *pair,
                        struct ggml_tensor *gate) {
    if (!p->ith){
        if(s31.glu && !s35.defer)s31_execute(p);
        s35_launch_gpu(p,pair);
        if(s31.glu && s35.defer==1)s31_execute(p);
    }
    for(;;) {
        if(s35.assist)s36_assist(p,pair->glu);
        int a=atomic_fetch_add_explicit(&s35.io,1,memory_order_relaxed);
        if(a>=3*s35.count)break;
        int g=a/3,k=a%3,e=s35.groups[g].expert;
        e20io.pointer[k][e]=e20_get(e,k);
        if(k==2)s35_mark(p,pair->glu,g);else s35_post(g,k);
    }
    for(;;){
        int q=atomic_fetch_add_explicit(&s35.take,1,memory_order_relaxed);
        if(q>=3*s35.count*s35_chunks)break;
        int z;
        if(s35.assist && !(q&3))s36_assist(p,pair->glu);
        while(!(z=atomic_load_explicit(&s35.published[q/s35_chunks],memory_order_acquire))){
            if(s35.assist)s36_assist(p,pair->glu);
            _mm_pause();
        }
        const int g=(z-1)/3,proj=(z-1)%3;
        const struct s35_group *b=&s35.groups[g];
        const int nb=proj==2?9:20, nr=proj==2?5120:2304;
        const int step=nr/s35_chunks, r=(q%s35_chunks)*step;
        const unsigned char *x[6];float *y[6];
        for (int i=0;i<b->count;i++){
            const int id=b->slots[i];
            x[i]=proj==2?s35.cpu_quant[id]:(const uint8_t*)p->wdata+(id/6)*20*292;
            y[i]=proj==2?s35.result[id]+r:(float*)(proj?pair->up->data:gate->data)+id*2304+r;
        }
        const uint8_t *weights=e20io.pointer[proj][b->expert];
        s4_vnni_many(weights+(size_t)r*nb*84,x,y,step,nb,b->count);
        if(proj!=2)s35_mark(p,pair->glu,g);
    }
    s40_park(p,pair->glu);
    if(!p->ith){
        if(s35.pending)s4_hybrid()->complete(s35.result,5120*4,6*5120*4);
        if(!s35.valid)++s35.fallback;
    }
    ggml_barrier(p->threadpool);
    pair->chain=s35.valid!=0;
    pair->done=true;
}
static inline void s35_finish(const struct ggml_compute_params *p,struct ggml_tensor *out,bool check) {
    const size_t size=ggml_nbytes(out);
    const size_t begin=64*((size/64)*p->ith/p->nth),end=64*((size/64)*(p->ith+1)/p->nth);
    char *dest=(char*)out->data+begin;
    const char *src=(const char*)s35.result+begin;
    if(check) {
        if(memcmp(dest,src,end-begin))GGML_ABORT("S35 routed pipeline result mismatch");
    }else memcpy(dest,src,end-begin);
    if(!p->ith) {
        if(check)s35.checked+=size/4;
        if(++s35.calls<=2 || s35.calls%250==0)
            fprintf(stderr,"S35 chain=%llu fp32=%llu host=%llu gpu=%llu fallback=%llu\n",
                    s35.calls,s35.checked,s35.cpu_rows,s35.gpu_rows,s35.fallback);
    }
}
#endif
