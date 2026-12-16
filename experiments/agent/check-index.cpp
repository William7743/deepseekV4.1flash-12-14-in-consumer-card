#include "ggml-cpu.h"
#include "ggml.h"
#include <omp.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstring>
#include <chrono>
extern "C" int s4_index_check(int,ggml_tensor *,int,int,void *,size_t);
static ggml_tensor make(void *data, ggml_type type, int d,int n,int h) {
    ggml_tensor t{};
    t.data=data;t.type=type;t.ne[0]=d;t.ne[1]=n;t.ne[2]=h;t.ne[3]=1;
    t.nb[0]=(type==GGML_TYPE_F32)?4:2;
    for(int i=1;i<4;i++) t.nb[i]=t.nb[i-1]*t.ne[i-1];
    return t;
}
extern "C" int s4_index_gpu(int,const float *,const uint16_t *,const float *,float *,int,int,size_t);
extern "C" void s4_index_clear();
static void check(int nq,int nk,int nth,int reps,int stride,int mode_max) {
    constexpr int D=128,H=32;
    std::vector<float> query(nq*H*D),weights(nq*H),a(size_t(nq)*nk),b(a.size()),wk(256*nth);
    std::vector<uint16_t> key(size_t(nk)*stride),mask(size_t(nk)*nq,0);
    std::mt19937 g(1729+nq+nk);
    std::uniform_real_distribution<float> rnd(-1,1);
    for (auto &x:query) x=rnd(g)*2;
    for (auto &x:key) x=_cvtss_sh(rnd(g)*2,_MM_FROUND_TO_NEAREST_INT);
    for (auto &x:weights) x=rnd(g)*0.01f;
    for(int r=0;r<nq;r++) {
        int hide=(r*23)%std::min(60,nk);
        for(int i=nk-hide;i<nk;i++) mask[size_t(r)*nk+i]=0xfc00;
    }
    auto q=make(query.data(),GGML_TYPE_F32,D,H,nq);
    auto k=make(key.data(),GGML_TYPE_F16,D,1,nk);
    k.nb[2]=stride*2;
    k.nb[3]=size_t(nk)*stride*2;
    auto m=make(mask.data(),GGML_TYPE_F16,nk,nq,1);
    auto w=make(weights.data(),GGML_TYPE_F32,H,nq,1);
    auto dst=make(a.data(),GGML_TYPE_F32,nk,nq,1);
    dst.src[0]=&q;dst.src[1]=&k;dst.src[2]=&w;dst.src[3]=&m;
    for(int i=0;i<reps;i++) for(int mode=0;mode<=mode_max;mode++) {
        float *target=mode?b.data():a.data();
        dst.data=target;
        memset(target,0xff,a.size()*4);
        double start=omp_get_wtime();
        if(mode<=1) {
            #pragma omp parallel num_threads(nth)
            {
                if(!s4_index_check(mode,&dst,omp_get_thread_num(),omp_get_num_threads(),wk.data(),wk.size()*4)) std::abort();
            }
        } else {
            if(!s4_index_gpu(mode-1,query.data(),key.data(),weights.data(),target,nq,nk,stride*2)) {
                fprintf(stderr,"gpu failed mode %d\n",mode-1);exit(2);
            }
            #pragma omp parallel for num_threads(nth)
            for(size_t j=0;j<a.size();j++) target[j]+=_cvtsh_ss(mask[j]);
        }
        double ms=(omp_get_wtime()-start)*1e3;
        size_t diff=0,first=0;
        float max=0;
        for(size_t j=0;j<a.size();j++){
            if(std::isnan(a[j])||std::isnan(target[j])) std::abort();
            if(memcmp(&a[j],target+j,4)) {
                if(!diff) first=j;
                diff++;max=std::max(max,std::abs(a[j]-target[j]));
            }
        }
        printf("%d,%d,%d,%d,%d,%d,%.6f,%zu,%.9g\n",nq,nk,nth,stride,i,mode,ms,diff,max);
        fflush(stdout);
        if(diff) fprintf(stderr,"mode %d first %zu %a %a\n",mode,first,a[first],target[first]);
    }
}
int main(int argc,char **argv) {
    ggml_cpu_init();
    unsetenv("S4_DECODE");
    puts("queries,keys,threads,stride,repeat,mode,time_ms,differing_fp32,max_error");
    if(argc==7){check(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]));}
    else{
        check(7,113,14,1,640,9);
        check(64,1024,14,2,128,9);
        check(512,4096,14,2,640,9);
        check(64,66560,14,2,640,9);
    }
    s4_index_clear();
}
