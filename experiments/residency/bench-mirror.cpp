// CPU partitioning harness for the production GGML index dispatch.
// Build a disposable binary with OpenMP, the patched headers and ggml-base.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <immintrin.h>
#include <random>
#include <vector>
#include <omp.h>
#include "ggml.h"

struct ggml_compute_params { int ith, nth; bool use_ref; void *wdata; size_t wsize; void *threadpool; };
static void ggml_barrier(void *) {
#pragma omp barrier
}
static void ggml_vec_dot_f32(int, float*, size_t, const float*, size_t, const float*, size_t, int) {
    // Shadow mode 128 belongs to the service. The independent oracle below
    // replaces the entire device key image before computing each reference.
    std::abort();
}
#include "s4-cont-persist.h"
using namespace std;
static ggml_tensor make(void *data,ggml_type kind,int a,int b,int c) {
    ggml_tensor x{};x.type=kind;x.data=data;
    x.ne[0]=a;x.ne[1]=b;x.ne[2]=c;x.ne[3]=1;
    x.nb[0]=kind==GGML_TYPE_F32?4:2;
    for(int i=1;i<4;++i)x.nb[i]=x.nb[i-1]*x.ne[i-1];
    return x;
}
static constexpr int maxk=139264, maxq=6, nth=14;
struct Trial {
    std::mt19937 rng{181241};
    vector<uint16_t> key,mask;
    vector<float> q,w,y,ref;
    alignas(64) unsigned char scratch[16384];
    s4_cont_index::Binding gpu;
    Trial():key(maxk*640),mask(maxk*maxq),q(maxq*4096),w(maxq*32),y(maxq*maxk),ref(maxq*maxk) {
        if(!gpu.begin||!gpu.end||!gpu.prime||!gpu.repair||!gpu.finish)abort();
        for(int i=0;i<maxk;i++)change(i);
        for(float& f:q)f=(int(rng()%8192)-4096)/4096.f;
        for(float& f:w)f=(int(rng()%8192)-4096)/4096.f;
        for(size_t j=0;j<mask.size();++j)mask[j]=j%13==0?0xfc00:0;
    }
    void change(int r) {
        for(int j=0;j<128;j++)key[size_t(r)*640+j]=_cvtss_sh((int(rng()%8192)-4096)/4096.f,0);
    }
    void oracle(int n,int t){
        int known=0;
        auto *img=gpu.begin(3,t,n,&known);
        if(!img)abort();
        for(int i=0;i<n;++i)memcpy(img+128*i,key.data()+640*i,256);
        auto *out=gpu.end(3,q.data(),w.data(),t,n,0,n);
        if(!out)abort();
        for(int j=0;j<n*t;j++)ref[j]=out[j]+_cvtsh_ss(mask[j]);
        gpu.finish();
    }
    double run(int n,int t,bool prime){
        auto a=make(q.data(),GGML_TYPE_F32,128,32,t);
        auto k=make(key.data(),GGML_TYPE_F16,128,1,n);
        k.nb[1]=k.nb[2]=1280;k.nb[3]=1280*n;
        auto b=make(w.data(),GGML_TYPE_F32,32,t,1);
        auto m=make(mask.data(),GGML_TYPE_F16,n,t,1);
        auto dst=make(y.data(),GGML_TYPE_F32,n,t,1);
        dst.src[0]=&a;dst.src[1]=&k;dst.src[2]=&b;dst.src[3]=&m;
        snprintf(dst.name,sizeof(dst.name),"idx_score-2");
        const double begin=omp_get_wtime();
#pragma omp parallel num_threads(nth)
        {
            ggml_compute_params p{omp_get_thread_num(),omp_get_num_threads(),false,scratch,sizeof(scratch),scratch};
            if(!s4_cont_index::run(&p,&dst,8|(prime?256:0)))abort();
        }
        return (omp_get_wtime()-begin)*1e6;
    }
    void test(int n,int t,int kind,const char* label,int reps){
        std::vector<double> times[2];
        long long bad=0,checked=0;
        for(int j=0;j<reps*2+4;++j){
            int opt=(j%4==1||j%4==2);
            if(j<2)opt=1;
            q[(j*11)%(t*4096)]-=.005f;w[j%(32*t)]+=.001f;
            mask[(j*401+31)%n]^=0xfc00;
            if(kind==1)for(int i=n-3;i<n;++i)change(i);
            if(kind==2){change(8);change(n/2+3);change(n-200);}
            if(kind==3){for(int k=0;k<24;k++)change(rng()%n);}
            if(kind==4){change(n/4-23);change(n/4+926);}
            if(kind==5){for(int k=0;k<n;k++)key[640*k]^=1;}
            if(kind==6){for(int i=0;i<7;i++)change(i);}
            double us=run(n,t,opt);
            oracle(n,t);
            for(int r=0;r<n*t;r++)bad+=memcmp(&ref[r],&y[r],4)!=0;
            checked+=1LL*n*t;
            if(j>=4)times[opt].push_back(us);
        }
        auto med=[](vector<double> a){sort(a.begin(),a.end());return .5*(a[a.size()/2]+a[(a.size()-1)/2]);};
        printf("%s,%d,%d,%d,%lld,%lld,%.3f,%.3f\n",label,n,t,reps,checked,bad,med(times[0]),med(times[1]));
        fflush(stdout);
        if(bad)exit(42);
    }
};
int main() {
    puts("case,keys,positions,repeats_per_arm,values_checked,differences,serial_us,overlap_us");
    Trial z;
    for(int n:{66304,132352}){
        z.test(n,3,0,"clean",12);
        z.test(n,3,1,"tail",12);
        z.test(n,3,2,"distant",10);
        z.test(n,3,3,"fragmented",5);
        z.test(n,3,4,"middle",5);
        z.test(n,3,5,"rewrite",3);
        z.test(n,3,6,"front",4);
        z.test(n,5,1,"wider",6);
    }
    z.test(65536,3,1,"rollback",4);
    z.test(66303,3,1,"unaligned",4);
    z.test(132352,3,1,"regrow",6);
    z.test(139264,3,2,"allocate",4);
}
