#pragma once
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && GGML_USE_LLAMAFILE
#include "s4-host8.h"
#include <pthread.h>
// One active model. Only the graph leader changes the allocation. A mutex
// excludes any concurrent team using the same process-local scratchpad.
static struct {
    s4h8_a *packed;
    size_t capacity;
    float *trial;
    atomic_int ready;
} s4h8;
static pthread_mutex_t s4h8_mutex=PTHREAD_MUTEX_INITIALIZER;
static bool s4h8_try(const struct ggml_compute_params *p,struct ggml_tensor *dst) {
    const struct ggml_tensor *w=dst->src[0],*x=dst->src[1];
    if(p->use_ref || p->nth<2 || !p->threadpool || !p->wdata || !w || !x ||
       w->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
       !w->buffer || strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped") ||
       w->ne[0]<512 || w->ne[0]>8192 || w->ne[0]%32 || w->ne[0]!=x->ne[0] ||
       w->ne[1]<512 || w->ne[1]>32768 || w->ne[1]%8 || w->ne[2]<1 || w->ne[2]>8 ||
       x->ne[1]<32 || x->ne[1]>2048 || x->ne[2]!=w->ne[2] || x->ne[3]!=1 || w->ne[3]!=1 ||
       !ggml_is_contiguous(w) || !ggml_is_contiguous(dst)) return false;
    const int ith=p->ith,nth=p->nth;
    const int nb=(int)w->ne[0]/32,nr=(int)w->ne[1],t=(int)x->ne[1],ng=(int)w->ne[2];
    const int tiles=(t+3)/4;
    const size_t nbytes=sizeof(s4h8_a)*(size_t)nb*tiles*ng,nout=(size_t)nr*t*ng;
    if(nbytes>256u*1024*1024 || nout>128u*1024*1024) return false;
    const bool verify=getenv("S4_HOST8_VERIFY")!=NULL;
    if(!ith) {
        pthread_mutex_lock(&s4h8_mutex);
        if(nbytes>s4h8.capacity) {
            free(s4h8.packed);
            void *temp=NULL;
            if (posix_memalign(&temp,64,nbytes))temp=NULL;
            s4h8.packed=temp;
            s4h8.capacity=temp?nbytes:0;
        }
        s4h8.trial=verify?malloc(nout*sizeof(float)):NULL;
        atomic_store_explicit(&s4h8.ready,(s4h8.packed && (!verify || s4h8.trial)),memory_order_relaxed);
    }
    ggml_barrier(p->threadpool);
    if(atomic_load_explicit(&s4h8.ready,memory_order_relaxed)) {
        for(int j=ith;j<ng*tiles;j+=nth) {
            const int pos=(j%tiles)*4;
            if(!s4h8_prepare_x(s4h8.packed+nb*j,p->wdata,nb,(j/tiles)*t+pos,t-pos))
                atomic_store_explicit(&s4h8.ready,0,memory_order_relaxed);
        }
    }
    ggml_barrier(p->threadpool);
    const bool ready=atomic_load_explicit(&s4h8.ready,memory_order_relaxed);
    if(ready){
        s4h8_part(w->data,s4h8.packed,verify?s4h8.trial:dst->data,nb,nr,t,ng,ith,nth);
        if(verify) {
            for(int g=0;g<ng;g++) {
                GGML_ASSERT(llamafile_sgemm(p,nr,t,nb,(const unsigned char*)w->data+g*nr*nb*34,nb,
                            (const unsigned char*)p->wdata+g*t*nb*34,nb,(float*)dst->data+g*t*nr,nr,
                            GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32));
            }
            ggml_barrier(p->threadpool);
            const size_t begin=nout*ith/nth,end=nout*(ith+1)/nth;
            if (memcmp((float*)dst->data+begin,s4h8.trial+begin,(end-begin)*4)) {
                size_t k=begin;
                while(k<end && !memcmp((float*)dst->data+k,s4h8.trial+k,4))++k;
                GGML_ABORT("S4 host8 mismatch at %s index %zu",w->name,k);
            }
        }
    }
    ggml_barrier(p->threadpool);
    if(!ith) {
        if(ready && (verify || getenv("S4_HOST8_TRACE"))) {
            static uint64_t calls,elements;
            calls++;elements+=nout;
            if (calls<=8 || calls%250==0)
                fprintf(stderr,"S4 host8 calls=%lu elements=%lu verify=%d shape=%d,%d,%d,%d\n",
                       calls,elements,verify,nb*32,nr,t,ng);
        }
        free(s4h8.trial);
        s4h8.trial=NULL;
        pthread_mutex_unlock(&s4h8_mutex);
    }
    return ready;
}
#endif
