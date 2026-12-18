#pragma once
// The one-slot engine has one active CPU graph. Only worker zero writes these
// buffers. Its peers observe ready after the ordinary routed-node barrier.
static struct {
    _Alignas(64) float gate[6*2304], up[6*2304], product[6*2304], result[6*5120];
    _Alignas(64) block_q8_0 quant[6*72];
    struct ggml_tensor *glu, *down;
    bool ready;
    unsigned long long calls, checked;
} s31;
static void s31_prepare(const struct ggml_cgraph *g, int n) {
    s31.glu=NULL;
    GGML_ASSERT(!s31.ready);
    if (n<0 || n+3>=g->n_nodes || !g->use_counts || !getenv("E31_SHARED") ||
        !getenv("S4_MIXED_WORKLOAD") || getenv("S4_SHARED_VERIFY") ||
        getenv("S4_ROWS_VERIFY") || getenv("S4_SPLIT_SHADOW"))return;
    struct ggml_tensor *gate=g->nodes[n],*up=g->nodes[n+1];
    struct ggml_tensor *glu=g->nodes[n+2],*down=g->nodes[n+3];
    const struct ggml_tensor *w=down->src[0];
    const int64_t t=gate->ne[1];
    if (t<4 || t>6 || glu->op!=GGML_OP_GLU || down->op!=GGML_OP_MUL_MAT ||
        glu->type!=GGML_TYPE_F32 || down->type!=GGML_TYPE_F32 ||
        glu->src[0]!=gate || glu->src[1]!=up || glu->src[2] || down->src[1]!=glu ||
        down->src[2] || down->src[3] || !w || w->type!=GGML_TYPE_Q8_0 ||
        !w->buffer || !w->extra || strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped") ||
        !strstr(w->name,".ffn_down_shexp.weight") || w->ne[0]!=2304 || w->ne[1]!=5120 ||
        w->ne[2]!=1 || w->ne[3]!=1 || !ggml_is_contiguous(w) ||
        down->ne[0]!=5120 || down->ne[1]!=t || down->ne[2]!=1 || down->ne[3]!=1 ||
        !ggml_is_contiguous(down) || !ggml_is_contiguous(glu) || !ggml_are_same_shape(glu,gate) ||
        ggml_get_src_scale(down,0) || ggml_get_src_scale(down,1) ||
        !(down->flags & GGML_TENSOR_FLAG_COMPUTE))return;
    const enum ggml_glu_op kind=ggml_get_glu_op(glu);
    if (kind!=GGML_GLU_OP_SWIGLU && kind!=GGML_GLU_OP_SWIGLU_CLAMP)return;
    for(int z=n;z<n+3;z++){
        if (!(g->nodes[z]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            (g->nodes[z]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(g,z)!=1)return;
    }
    const uint64_t magic=*(const uint64_t *)w->extra;
    if(magic!=UINT64_C(0x53444e5351303038) && magic!=UINT64_C(0x53444e5351303039))return;
    s31.glu=glu;s31.down=down;
}
static void s31_execute(const struct ggml_compute_params *p) {
    if (!s31.glu || s31.ready) return;
    struct ggml_tensor q=*s31.glu, gate=*q.src[0], up=*q.src[1];
    const int t=(int)q.ne[1];
    gate.data=s31.gate; up.data=s31.up;
    q.src[0]=&gate; q.src[1]=&up; q.data=s31.product;
    // Complete the asynchronous gate and up on their submitting worker.
    // Keep the original CPU nonlinear function and float-to-Q8 conversion.
    s4_hybrid()->shared_done(gate.data,up.data,0);
    struct ggml_compute_params local=*p;
    local.ith=0;local.nth=1;local.wdata=NULL;local.wsize=0;
    ggml_compute_forward_glu(&local,&q);
    for (int i=0;i<t;i++)
        type_traits_cpu[GGML_TYPE_Q8_0].from_float(s31.product+i*2304,s31.quant+i*72,2304);
    s4_hybrid()->rows(s31.down->src[0]->data,s31.quant,s31.result,72,5120,5120,1,t,5120*4,5120*4*t,0);
    s31.ready=true;
}
static void s31_collect(struct ggml_compute_params *p) {
    struct ggml_tensor *d=s31.down;
    const size_t bytes=ggml_nbytes(d);
    if(getenv("E31_CHECK")){
        if(!p->ith){
            memcpy(s31.glu->src[0]->data,s31.gate,ggml_nbytes(s31.glu));
            memcpy(s31.glu->src[1]->data,s31.up,ggml_nbytes(s31.glu));
        }
        ggml_barrier(p->threadpool);
        ggml_compute_forward_glu(p,s31.glu);
        ggml_barrier(p->threadpool);
        ggml_compute_forward_mul_mat(p,d);
        ggml_barrier(p->threadpool);
        if(!p->ith){
            if(memcmp(d->data,s31.result,bytes))GGML_ABORT("S31 shared result differs from reference");
            s31.checked+=bytes/4;
        }
    }else if(!p->ith){
        memcpy(d->data,s31.result,bytes);
    }
    // All peers must finish reading the decision before clearing it.
    ggml_barrier(p->threadpool);
    if(!p->ith){
        if(++s31.calls<=2 || s31.calls%250==0)
            fprintf(stderr,"S29 shared_calls=%llu checked=%llu\n",s31.calls,s31.checked);
        s31.glu=NULL;
        s31.ready=false;
    }
}
