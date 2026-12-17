#include "ggml.h"
#include "ggml-cpu.h"
#include "llamafile/sgemm.h"
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <algorithm>
#include <omp.h>
struct ggml_compute_params {int ith,nth; size_t wsize; void *wdata; void *tp; bool use_ref;};
extern "C" int s4_wide8(int,const void *,const void *,float *,int,int,int,int,int,int);
extern "C" void s4_release_rows();
struct Block {uint16_t scale;int8_t values[32];};
static_assert(sizeof(Block)==34);
static void trial(int width,int nr,int t,int ng,int keep,int gpu,int mode0,int mode1,int reps) {
    int nb=width/32;
    std::vector<Block> w(size_t(nb)*nr*ng),x(size_t(nb)*t*ng);
    std::vector<float> ref(size_t(nr)*ng*t),y(ref.size());
    std::mt19937 rng(1214+width+nr+t+ng);
    auto fill=[&](Block &b){
        b.scale=_cvtss_sh(float(1+rng()%513)*0.0001f,_MM_FROUND_TO_NEAREST_INT);
        for (int i=0;i<32;i++) b.values[i]=int(rng()%255)-127;
    };
    for(auto &b:w)fill(b);
    for(auto &b:x)fill(b);
    w[0].values[10]=-128;
    double start=omp_get_wtime();
    #pragma omp parallel num_threads(14)
    {
        ggml_compute_params p{};p.ith=omp_get_thread_num();p.nth=omp_get_num_threads();
        for (int g=0;g<ng;g++)
            if (!llamafile_sgemm(&p,nr,t,nb,w.data()+size_t(g)*nr*nb,nb,
                  x.data()+size_t(g)*t*nb,nb,ref.data()+size_t(g)*nr*t,nr,
                  GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32)) std::abort();
    }
    double cpu=(omp_get_wtime()-start)*1e3;
    for (int mode=mode0;mode<=mode1;mode++) {
        for(int rep=0;rep<reps;rep++){
            const bool original=rep==1||rep==2||rep==5;
            if(original)setenv("S4_W8_ORIGINAL_COPY","1",1);
            else unsetenv("S4_W8_ORIGINAL_COPY");
            std::fill(y.begin(),y.end(),NAN);
            start=omp_get_wtime();
            if(!s4_wide8(mode,w.data(),x.data(),y.data(),nb,gpu,nr,t,ng,keep))std::abort();
            double ms=(omp_get_wtime()-start)*1e3;
            size_t diff=0,first=0;float max=0;
            for(size_t j=0;j<ref.size();j++){
                if(j%nr>=size_t(gpu)){
                    if(!std::isnan(y[j]))std::abort();
                    continue;
                }
                if(!std::isfinite(ref[j])||!std::isfinite(y[j]))std::abort();
                if(memcmp(&ref[j],&y[j],4)){
                    if(!diff)first=j;
                    diff++;max=std::max(max,std::abs(ref[j]-y[j]));
                }
            }
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%zu,%.9g,%d\n",
                  width,nr,t,ng,keep,gpu,rep,mode,rep||mode>mode0,ng*t*gpu,cpu,ms,diff,max,int(original));
            fflush(stdout);
            if(diff){fprintf(stderr,"mode %d first %zu %a %a\n",mode,first,ref[first],y[first]);exit(2);}
        }
    }
    s4_release_rows();
}
int main(int argc,char**argv){
    ggml_cpu_init();
    puts("width,rows,tokens,groups,stored,gpu,repeat,mode,resident,floats,reference_ms,gpu_ms,differences,max_error,original");
    if(argc==10) {
        trial(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7]),atoi(argv[8]),atoi(argv[9]));
        return 0;
    }
    for (int t:{65,130,512,2048}){
        trial(1280,32768,t,1,19664,19664,1,1,6);
        trial(4096,1024,t,8,1024,640,1,1,6);
        trial(8192,5120,t,1,5120,3072,1,1,6);
    }
}
