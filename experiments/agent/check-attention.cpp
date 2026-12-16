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
extern "C" int s4_check_sparse(int,ggml_tensor *,int,int,void *,size_t);
static ggml_tensor make(void *data, ggml_type type, int d,int n,int h) {
    ggml_tensor t{};
    t.data=data;t.type=type;t.ne[0]=d;t.ne[1]=n;t.ne[2]=h;t.ne[3]=1;
    t.nb[0]=(type==GGML_TYPE_F32)?4:2;
    for(int i=1;i<4;i++) t.nb[i]=t.nb[i-1]*t.ne[i-1];
    return t;
}
static void check(int nq,int nk,int nv,int nth,int reps,int pattern) {
    constexpr int D=512,H=64;
    std::vector<float> query(nq*H*D),sinks(H),a(query.size()),b(a.size()),wk(150000*nth);
    std::vector<uint16_t> key(size_t(nk)*D),mask(size_t(nk)*nq,0xfc00);
    std::mt19937 g(1729+nq+nk+pattern);
    std::uniform_real_distribution<float> rnd(-1,1);
    for (auto &x:query) x=rnd(g)*2;
    for (auto &x:key) x=_cvtss_sh(rnd(g)*2,_MM_FROUND_TO_NEAREST_INT);
    for (auto &x:sinks) x=rnd(g)*6;
    std::vector<int> ids(nk);
    for (int r=0;r<nq;r++) {
        int count=std::min(nv,nk);
        if(pattern==1) count=std::max(1,count-int(g()%count));
        int window=std::min(count,128);
        std::iota(ids.begin(),ids.end(),0);
        std::shuffle(ids.begin()+window,ids.end(),g);
        for(int j=0;j<count;j++) mask[size_t(r)*nk+ids[j]]=0;
        if(pattern==3 && r==0) mask[0]=_cvtss_sh(-0.25f,0);
        if(pattern==4 && r==0) std::fill(mask.begin(),mask.begin()+nk,0xfc00);
    }
    auto q=make(query.data(),GGML_TYPE_F32,D,H,nq);
    std::swap(q.ne[1],q.ne[2]);std::swap(q.nb[1],q.nb[2]);
    auto k=make(key.data(),GGML_TYPE_F16,D,nk,1);
    auto m=make(mask.data(),GGML_TYPE_F16,nk,nq,1);
    auto s=make(sinks.data(),GGML_TYPE_F32,H,1,1);
    auto dst=make(a.data(),GGML_TYPE_F32,D,H,nq);
    dst.src[0]=&q;dst.src[1]=&k;dst.src[2]=&k;dst.src[3]=&m;dst.src[4]=pattern==2?nullptr:&s;
    float scale=1.0f/std::sqrt(float(D));
    memcpy(dst.op_params,&scale,4);
    auto run=[&](int impl){
        dst.data=impl?b.data():a.data();
        double start=omp_get_wtime();
        #pragma omp parallel num_threads(nth)
        {
            if(!s4_check_sparse(impl,&dst,omp_get_thread_num(),omp_get_num_threads(),wk.data(),wk.size()*4)) std::abort();
        }
        return (omp_get_wtime()-start)*1e3;
    };
    for(int i=0;i<reps;i++){
        double orig=0,fast=0;
        if (i%2==0) {orig=run(0);fast=run(1);}
        else {fast=run(1);orig=run(0);}
        size_t diff=0,first=0;
        float max=0;
        for(size_t j=0;j<a.size();j++){
            if(!std::isfinite(a[j])||!std::isfinite(b[j])) std::abort();
            if(memcmp(&a[j],&b[j],4)) {
                if(!diff) first=j;
                diff++;max=std::max(max,std::abs(a[j]-b[j]));
            }
        }
        printf("%d,%d,%d,%d,%d,%d,%.4f,%.4f,%zu,%.9g\n",nq,nk,nv,nth,pattern,i,orig,fast,diff,max);
        fflush(stdout);
        if(diff){fprintf(stderr,"first %zu %a %a\n",first,a[first],b[first]);exit(2);}
    }
}
int main(int argc,char **argv) {
    ggml_cpu_init();
    puts("queries,keys,visible,threads,pattern,repeat,tiled_ms,sparse_ms,differing_fp32,max_error");
    if(argc==7){check(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]));return 0;}
    check(64,128,128,14,3,0);
    check(67,767,640,14,2,1);
    check(65,513,311,14,1,2);
    check(64,257,182,14,1,3);
    check(64,385,64,14,1,4);
    check(66,701,641,14,1,0);
    check(128,1024,640,14,3,0);
    check(128,4096,640,14,3,0);
    check(64,16384,640,14,2,0);
    check(64,66560,640,14,2,0);
}
