#pragma once
// Runs of small CPU F32 operations. Nothing in the eligible list changes
// device state or consults the routed scheduler. Views are metadata only.
static inline int tiny76(const struct ggml_cgraph *g,int first) {
    int count=0,last=first;
    for(int i=first;i<g->n_nodes && i<first+14;i++) {
        const struct ggml_tensor *v=g->nodes[i];
        if(ggml_op_is_empty(v->op) || !(v->flags&GGML_TENSOR_FLAG_COMPUTE))continue;
        if(v->type!=GGML_TYPE_F32 || !v->data || !v->src[0] || v->extra ||
           !ggml_is_contiguous(v) || ggml_nelements(v)>128 || ggml_nelements(v->src[0])>256 ||
           v->src[0]->type!=GGML_TYPE_F32 || v->src[0]->extra)break;
        switch(v->op) {
        case GGML_OP_MUL:case GGML_OP_ADD:case GGML_OP_DIV:
            if(!v->src[1] || v->src[1]->type!=GGML_TYPE_F32 || v->src[1]->extra ||
               ggml_nelements(v->src[1])>256)return count>1?last-first:0;
            break;
        case GGML_OP_UNARY:case GGML_OP_SUM_ROWS:case GGML_OP_SCALE:
        case GGML_OP_SQRT:break;
        // Do not cross a deferred attention projection join.
        case GGML_OP_DSV4_HC_COMB:return count>=1?i-first:0;
        default:return count>1?last-first:0;
        }
        ++count;last=i;
    }
    return count>1?last-first:0;
}

static inline void run_tiny76(const struct ggml_cgraph *g,int first,int extent,
                              const struct ggml_compute_params *params) {
    if(params->ith)return;
    struct ggml_compute_params one=*params;
    one.nth=1;
    int executed=0;
    for(int i=first;i<=first+extent;++i) {
        struct ggml_tensor *v=g->nodes[i];
        if(ggml_op_is_empty(v->op) || !(v->flags&GGML_TENSOR_FLAG_COMPUTE))continue;
        ggml_compute_forward(&one,v);
        ++executed;
    }
    if(vclock.active) vclock.batches+=(unsigned)(executed-1);
}
