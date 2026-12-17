#include "s4-amx.h"
#include <vector>
#include <random>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <omp.h>
struct Q2 {unsigned char sc[16],q[64];uint16_t d,dm;};
struct A {float d;int8_t q[256];int16_t sums[16];};
static_assert(sizeof(Q2)==84 && sizeof(A)==292);
extern "C" double verify_cpu(const void *,const void *,float *,int,int,int,int);
template<int nb>
static void verify(int experts,int rows,int mode,int reps) {
    constexpr int nr=46080/nb;
    const int total=rows*experts;
    std::vector<Q2> w(46080*experts);
    std::vector<A> x(nb*total);
    std::vector<float> ref(nr*total),ans(ref.size());
    std::mt19937 rng(1214+rows+nb+experts);
    for (auto &b:w) {
        for(auto &v:b.q) v=rng();
        for(auto &v:b.sc) v=rng();
        b.d=_cvtss_sh(float((rng()%113)+1)*.00013f,_MM_FROUND_TO_NEAREST_INT);
        b.dm=_cvtss_sh(float((rng()%95)+1)*.00019f,_MM_FROUND_TO_NEAREST_INT);
    }
    for (auto &a:x) {
        a.d=float(int(rng()%199)-99)*.00012f;
        for(int i=0;i<16;i++) {
            int sum=0;
            for(int j=0;j<16;j++) {
                int v=int(rng()%256)-128;
                a.q[i*16+j]=v;
                sum+=v;
            }
            a.sums[i]=sum;
        }
    }
    double cpu=verify_cpu(w.data(),x.data(),ref.data(),nb,nr,experts,rows);
    std::vector<int32_t> map(2*rows);
    for(int i=0;i<rows;i++)map[2*i+1]=i;
    std::fill(ans.begin(),ans.end(),0.f);
    std::vector<double> times;
    for(int rep=0;rep<=reps;rep++) {
        double begin=omp_get_wtime();
        #pragma omp parallel num_threads(14)
        {
            for(int e=0;e<experts;e++) {
                if (!s4am_compute((const unsigned char*)(w.data()+46080*e),
                       (const unsigned char*)(x.data()+e*rows*nb),ans.data()+e*nr*rows,
                       nb,nr,1,rows,map.data(),nr*4,nr*4,omp_get_thread_num(),omp_get_num_threads(),0))
                    std::abort();
            }
        }
        if(rep) times.push_back(1000*(omp_get_wtime()-begin));
    }
    std::sort(times.begin(),times.end());
    int diff=0,first=0;
    double err=0;
    for (size_t j=0;j<ref.size();j++) {
        if (!std::isfinite(ref[j]) || !std::isfinite(ans[j])) std::abort();
        if (memcmp(ref.data()+j,ans.data()+j,4)) {
            if (!diff) first=j;
            diff++;err=std::max(err,std::abs(double(ref[j])-ans[j]));
        }
    }
    printf("%d,%d,%d,%d,%d,%zu,%.5f,%.5f,%d,%.9g\n",nb*256,nr,experts,rows,mode,ans.size(),cpu,times[times.size()/2],diff,err);
    fflush(stdout);
    if (diff) {fprintf(stderr,"mismatch %d %a %a\n",first,ref[first],ans[first]);std::exit(2);}
}
extern "C" void ggml_cpu_init();
template<int nb>void sweep(int quick) {
    if(quick) {verify<nb>(1,13,0,3);verify<nb>(1,32,0,3);return;}
    for(int n:{8,9,13,16,17,25,35,64,127,257,511,512}) verify<nb>(1,n,0,5);
    for(int n:{8,15,22,49,96}) verify<nb>(12,n,1,5);
}
int main(int argc,char **){
    ggml_cpu_init();
    puts("width,outputs,experts,positions,mode,floats,tiled_ms,amx_ms,differences,max_error");
    sweep<20>(argc>1);
    sweep<9>(argc>1);
}
