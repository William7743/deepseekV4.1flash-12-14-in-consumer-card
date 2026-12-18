#pragma once
// Keep the six independent products and the five left-to-right additions.
// GGML may reuse both intermediates and the routing weights. Always finish
// reading them into private storage before publishing the final result.
static struct {
    _Alignas(64) float answer[6][5120];
    uint64_t calls,checked;
} s47sum;
static bool s47_sum_ok(const struct ggml_cgraph *g,int i) {
    if(!getenv("E47_SUM") || i+15>=g->n_nodes || !g->use_counts)return false;
    struct ggml_tensor **z=g->nodes+i;
    const struct ggml_tensor *d=z[3],*product=z[4],*w=product->src[1];
    const int t=d->ne[2];
    if (!w || product->op!=GGML_OP_MUL || product->src[0]!=d || product->src[2] ||
        w->type!=GGML_TYPE_F32 || w->ne[0]!=1 || w->ne[1]!=6 || w->ne[2]!=t ||
        w->ne[3]!=1 || !ggml_is_contiguous(w) || !ggml_are_same_shape(d,product) ||
        !ggml_is_contiguous(product) || !(product->flags&GGML_TENSOR_FLAG_COMPUTE))return false;
    for(int k=3;k<=15;k++) {
        if(z[k]->type!=GGML_TYPE_F32 || (k<15 && ((z[k]->flags&GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(g,i+k)!=(k==4?6:1))))return false;
    }
    for(int j=0;j<6;j++){
        const struct ggml_tensor *v=z[5+j];
        if(v->op!=GGML_OP_VIEW || v->src[0]!=product || v->ne[0]!=5120 || v->ne[1]!=t ||
           v->ne[2]!=1 || v->ne[3]!=1 || v->nb[0]!=4 || v->nb[1]!=6*5120*4 ||
           v->data!=(float *)product->data+j*5120)return false;
        if(j==0)continue;
        const struct ggml_tensor *a=z[10+j];
        if(a->op!=GGML_OP_ADD || a->src[0]!=(j==1?z[5]:z[9+j]) ||
           a->src[1]!=v || a->src[2] || !ggml_are_same_shape(a,v) ||
           !(a->flags&GGML_TENSOR_FLAG_COMPUTE) || !ggml_is_contiguous(a))return false;
    }
    return true;
}
static void s47_sum(struct ggml_compute_params *p,struct ggml_tensor **z,bool check) {
    const int t=z[3]->ne[2], lo=(t*320*p->ith)/p->nth,hi=(t*320*(p->ith+1))/p->nth;
    const float *w=z[4]->src[1]->data;
    for(int k=lo;k<hi;k++) {
        const int pos=k/320,offset=(k%320)*16;
        __m512 v=_mm512_setzero_ps();
        for(int e=0;e<6;e++){
            int id=6*pos+e;
            __m512 a=_mm512_load_ps(s35.result[id]+offset);
            __m512 b=_mm512_mul_round_ps(a,_mm512_set1_ps(w[id]),
                                        _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
            v=e?_mm512_add_ps(v,b):b;
        }
        _mm512_store_ps(s47sum.answer[pos]+offset,v);
    }
    ggml_barrier(p->threadpool);
    if (check) {
        for(int j=4;j<=15;j++) {
            if(j>=5 && j<=10)continue;
            ggml_compute_forward(p,z[j]);
            ggml_barrier(p->threadpool);
        }
    }
    const size_t start=(size_t)lo*64,size=(size_t)(hi-lo)*64;
    uint8_t *dest=(uint8_t *)z[15]->data+start;
    const uint8_t *src=(const uint8_t *)s47sum.answer+start;
    if(check) {
        if(memcmp(dest,src,size))GGML_ABORT("S47 ordered expert sum mismatch");
    }else memcpy(dest,src,size);
    if(!p->ith) {
        if(check)s47sum.checked+=(uint64_t)t*5120;
        if(++s47sum.calls<=2 || s47sum.calls%250==0)
            fprintf(stderr,"S47 reduction=%llu checked=%llu\n",
                    (unsigned long long)s47sum.calls,(unsigned long long)s47sum.checked);
    }
}
