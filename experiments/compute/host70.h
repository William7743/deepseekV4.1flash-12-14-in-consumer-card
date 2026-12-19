#pragma once
// Linux x86, single active graph, existing one-slot short/long classification.
#include "vector70.h"
struct c70_functions {
    int loaded, enabled, dense, vector, check, pending;
    int (*route)(int,const void *,const int *,int,float *,float *,unsigned char *);
    void (*issue)(const void *,const void *,int);
    void (*join)(float *,int);
    unsigned long long values, calls, checked, tasks, vec_shared;
};
static struct c70_functions c70;
static int c70_on(const char *name) {
    const char *v=getenv(name);
    return v && v[0]=='1' && !v[1];
}
static void c70_setup(void) {
    if(c70.loaded)return;
    c70.loaded=1;
    c70.vector=c70_on("S70_VECTOR");
    c70.check=c70_on("S70_CHECK");
    const char *path=getenv("S4_HYBRID_LIB");
    if(!path)return;
    void *lib=dlopen(path,RTLD_NOW|RTLD_NOLOAD);
    if(!lib)return;
    void *x=dlsym(lib,"s70_finish_route");
    memcpy(&c70.route,&x,sizeof(x));
    x=dlsym(lib,"s70_dense_start");
    memcpy(&c70.issue,&x,sizeof(x));
    x=dlsym(lib,"s70_dense_join");
    memcpy(&c70.join,&x,sizeof(x));
    c70.enabled=c70.route && c70_on("S70_FUSE");
    c70.dense=c70.issue && c70.join && c70_on("S70_DENSE");
    dlclose(lib);
}
static int c70_supported(const struct ggml_tensor *q) {
    return ggml_get_glu_op(q)==GGML_GLU_OP_SWIGLU_CLAMP && q->src[0] && q->src[1] &&
        q->ne[0]==2304 && ggml_get_op_params_f32(q,3)==10.f &&
        ggml_is_contiguous(q->src[0]) && ggml_is_contiguous(q->src[1]);
}
static inline void c70_activate(const struct ggml_compute_params *params, struct ggml_tensor *q,
                                int count, int active) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    if(active && c70.vector && c70_supported(q) &&
       c70_clamped(q->data,q->src[0]->data,q->src[1]->data,count)) {
        if(c70.check) {
            _Alignas(64) float original[2304*6];
            GGML_ASSERT(count<=2304*6);
            struct ggml_tensor r=*q;
            r.data=original;
            ggml_compute_forward_glu(params,&r);
            if(memcmp(q->data,original,(size_t)count*4))
                GGML_ABORT("C70 activation differs from CPU reference");
        }
        return;
    }
#else
    (void)count;(void)active;
#endif
    ggml_compute_forward_glu(params,q);
}
