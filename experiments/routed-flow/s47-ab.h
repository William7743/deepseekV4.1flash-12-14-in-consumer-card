#pragma once
// Host-side state belongs to the leader of one decode graph. Delay the
// projection copy through the independent hyper-connection computation.
// Only private MUSA staging is live until the final blocking join.
struct s47_ticket {
    int stop, t;
    bool check;
    const void *a,*b;
    float *y;
};
typedef void (*s47_submit_fn)(const void*,const void*,const void*,int);
typedef void (*s47_done_fn)(float*,int);
static struct {
    s47_submit_fn issue;
    s47_done_fn done;
    _Alignas(64) uint8_t packed[6*8*128*34];
    _Alignas(64) float reference[6*5120];
    unsigned long long calls,checked;
} s47ab;
static int s47_tail(const struct ggml_cgraph *g,int i) {
    if (!getenv("E47_AB") || !e20io.is_short || !e20io.is_short() ||
        !g->use_counts || ggml_node_get_use_count(g,i+3)!=1)return 0;
    const struct ggml_tensor *b=g->nodes[i+3];
    if ((b->flags&GGML_TENSOR_FLAG_OUTPUT) || !b->data)return 0;
    const uintptr_t begin=(uintptr_t)b->data,end=begin+ggml_nbytes(b);
    for(int k=i+4;k<g->n_nodes&&k<i+24;k++) {
        const struct ggml_tensor *v=g->nodes[k];
        if(v->op==GGML_OP_DSV4_HC_POST && v->src[0]==b && k>i+6 &&
                g->nodes[k-1]->op==GGML_OP_DSV4_HC_COMB &&
                (g->nodes[k-1]->flags&GGML_TENSOR_FLAG_COMPUTE))return k-1;
        switch(v->op) {
            case GGML_OP_RESHAPE:case GGML_OP_VIEW:case GGML_OP_RMS_NORM:
            case GGML_OP_MUL:case GGML_OP_SCALE:case GGML_OP_UNARY:
            case GGML_OP_ADD:case GGML_OP_DSV4_HC_COMB:break;
            case GGML_OP_MUL_MAT:
                if (!v->src[0] || v->src[0]->ne[1]!=24 || !strstr(v->src[0]->name,".hc_attn_fn.weight") ||
                    v->src[0]->extra)return 0;
                break;
            default:return 0;
        }
        for(int j=-1;j<GGML_MAX_SRC;j++) {
            const struct ggml_tensor *a=j<0?v:v->src[j];
            if(!a)continue;
            const uintptr_t at=(uintptr_t)a->data;
            if(a==b || (at<end && at+ggml_nbytes(a)>begin))return 0;
        }
    }
    return 0;
}
static bool s47_dispatch(struct s47_ticket *ticket,const struct ggml_cgraph *g,int i,
        const void *aw,const void *bw,const void *raw,float *dst,int t) {
    const int stop=s47_tail(g,i);
    if(!stop)return false;
    if(!s47ab.issue || !s47ab.done) {
        const char *path=getenv("S4_HYBRID_LIB");
        if(!path || *path!='/')return false;
        void *h=dlopen(path,RTLD_NOW|RTLD_NOLOAD);
        if(!h)return false;
        void *f=dlsym(h,"s47_ab_begin"),*j=dlsym(h,"s47_ab_end");
        memcpy(&s47ab.issue,&f,sizeof(f));memcpy(&s47ab.done,&j,sizeof(j));
        dlclose(h);
        if(!s47ab.issue || !s47ab.done)return false;
    }
    GGML_ASSERT(!ticket->stop && t>0 && t<=6);
    *ticket=(struct s47_ticket){stop,t,getenv("E47_CHECK")!=NULL,aw,bw,dst};
    if(ticket->check)memcpy(s47ab.packed,raw,(size_t)t*8*128*34);
    s47ab.issue(aw,bw,raw,t);
    return true;
}
static void s47_join(struct s47_ticket *ticket) {
    const int t=ticket->t;
    s47ab.done(ticket->y,t);
    if(ticket->check) {
        s4_hybrid()->ab(ticket->a,ticket->b,s47ab.packed,s47ab.reference,t);
        if(memcmp(ticket->y,s47ab.reference,(size_t)t*5120*4))
            GGML_ABORT("S47 AB mismatch");
        s47ab.checked+=t*5120;
    }
    if(++s47ab.calls<=2 || s47ab.calls%250==0)
        fprintf(stderr,"S47 dense=%llu checked=%llu\n",s47ab.calls,s47ab.checked);
    ticket->stop=0;
}
