#include "s4-host8.h"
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
struct Block {uint16_t scale;int8_t values[32];};
static_assert(sizeof(Block)==34);
static void trial(int width,int nr,int t,int ng,int repeat,int maxmode){
    const int nb=width/32;
    if(width%32||nr%32||nr<32||t<7||ng<1)std::abort();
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
    if(nb>256)std::abort();
    std::vector<s4h8_a> pack(size_t(nb)*ng*((t+3)/4));
    for (int rep=0;rep<repeat;rep++){
        double start=omp_get_wtime();
        #pragma omp parallel num_threads(14)
        {
            ggml_compute_params p{};p.ith=omp_get_thread_num();p.nth=omp_get_num_threads();
            for (int g=0;g<ng;g++)
                if (!llamafile_sgemm(&p,nr,t,nb,w.data()+size_t(g)*nr*nb,nb,
                      x.data()+size_t(g)*t*nb,nb,ref.data()+size_t(g)*nr*t,nr,
                      GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32))std::abort();
        }
        double cpu=(omp_get_wtime()-start)*1e3;
        for(int mode=1;mode<=maxmode;mode++){
            for(int hot=0;hot<=0;hot++){
                std::fill(y.begin(),y.end(),NAN);
                start=omp_get_wtime();
                #pragma omp parallel num_threads(14)
                {
                    int ith=omp_get_thread_num(),nth=omp_get_num_threads();
                    for(int i=ith;i<(t+3)/4*ng;i+=nth) {
                        const int j=i%((t+3)/4)*4,g=i/((t+3)/4);
                        if(!s4h8_prepare_x(pack.data()+i*nb,(const unsigned char*)x.data(),nb,g*t+j,t-j))std::abort();
                    }
                    #pragma omp barrier
                    s4h8_part((const unsigned char*)w.data(),pack.data(),y.data(),nb,nr,t,ng,ith,nth);
                }
                double ms=(omp_get_wtime()-start)*1e3;
                size_t diff=0,first=0;float max=0;
                for(size_t j=0;j<ref.size();j++){
                    if(!std::isfinite(ref[j])||!std::isfinite(y[j])) std::abort();
                    if(memcmp(&ref[j],&y[j],4)){
                        if(!diff)first=j;
                        diff++;max=std::max(max,std::abs(ref[j]-y[j]));
                    }
                }
                printf("%d,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%zu,%.9g\n",
                        width,nr,t,ng,rep,mode,hot,cpu,ms,diff,max);
                fflush(stdout);
                if(diff){fprintf(stderr,"mode %d first %zu %a %a\n",mode,first,ref[first],y[first]);exit(2);}
            }
        }
    }
}
int main(int argc,char**argv){
    ggml_cpu_init();
    puts("width,rows,tokens,groups,repeat,mode,resident,reference_ms,host8_ms,differences,max_error");
    if(argc==7){
        trial(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]));
    }else{
        trial(1280,64,96,1,3,1);
        for (int t:{7,31,32,33,64,67,130,255,513,1024,2048}) {
            trial(512,128,t,1,2,1);
            trial(1280,256,t,8,2,1);
        }
        trial(4096,1024,130,8,2,1);
        trial(2304,5120,130,1,2,1);
        trial(1280,32768,512,1,3,1);
        trial(4096,1024,512,8,3,1);
        trial(8192,5120,512,1,3,1);
        trial(6144,25600,512,1,3,1);
        trial(5120,2304,128,1,3,1);
    }

}
