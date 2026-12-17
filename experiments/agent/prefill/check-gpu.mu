#include "group.cuh"
#include <random>
using namespace s4g;
extern "C" double verify_cpu(const void *,const void *,float *,int,int,int,int);
template<int nb,int B,bool paired>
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
        b.d=__float2half(float((rng()%113)+1)*.00013f);
        b.dm=__float2half(float((rng()%95)+1)*.00019f);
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
    std::vector<Group> groups;
    s4q::PageIds ids{};
    for (int e=0;e<experts;e++) {
        ids.v[e]=experts-e-1;
        for (int r=0;r<rows;r+=8) {
            Group j{};
            j.first=e*rows+r;j.count=std::min(8,rows-r);j.slot=ids.v[e];
            for (int a=0;a<8;a++) j.x[a]=j.first+(a<j.count?a:0);
            groups.push_back(j);
        }
    }
    Group *jobs=nullptr;
    Q2 *raw=nullptr;
    s4q::Tile16 *weights=nullptr;
    A *acts=nullptr;
    float *out=nullptr;
    CK(musaMalloc((void**)&jobs,groups.size()*sizeof(Group)));
    CK(musaMalloc((void**)&raw,w.size()*sizeof(Q2)));
    CK(musaMalloc((void**)&weights,w.size()*sizeof(Q2)));
    CK(musaMalloc((void**)&acts,x.size()*sizeof(A)));
    CK(musaMalloc((void**)&out,ans.size()*sizeof(float)));
    CK(musaMemcpy(jobs,groups.data(),groups.size()*sizeof(Group),musaMemcpyHostToDevice));
    CK(musaMemcpy(raw,w.data(),w.size()*sizeof(Q2),musaMemcpyHostToDevice));
    CK(musaMemcpy(acts,x.data(),x.size()*sizeof(A),musaMemcpyHostToDevice));
    CK(musaMemset(out,0xff,ans.size()*sizeof(float)));
    s4q::transform_small<<<dim3((2*nb*nr+127)/128,experts),128>>>(raw,weights,nb,nr,ids);
    CK(musaGetLastError());
    auto run=[&]{
        grouped<nb,B,paired><<<dim3(nr/(16*B/32),groups.size()),B>>>(weights,acts,out,jobs);
    };
    run();
    CK(musaGetLastError());
    CK(musaMemcpy(ans.data(),out,ans.size()*sizeof(float),musaMemcpyDeviceToHost));
    size_t diff=0,first=0;
    double err=0;
    for (size_t j=0;j<ref.size();j++) {
        if (!std::isfinite(ref[j]) || !std::isfinite(ans[j])) std::abort();
        if (memcmp(ref.data()+j,ans.data()+j,4)) {
            if (!diff) first=j;
            diff++;err=std::max(err,std::abs(double(ref[j])-ans[j]));
        }
    }
    std::vector<double> times;
    for (int k=0;k<5;k++) {
        auto begin=std::chrono::steady_clock::now();
        for (int j=0;j<reps;j++) run();
        CK(musaDeviceSynchronize());
        times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/reps);
    }
    std::sort(times.begin(),times.end());
    printf("%d,%d,%d,%d,%d,%d,%d,%zu,%.5f,%.5f,%zu,%.9g\n",nb*256,nr,experts,rows,B,int(paired),mode,
        ans.size(),cpu,times[2],diff,err);
    fflush(stdout);
    if (diff) {fprintf(stderr,"mismatch %zu %a %a\n",first,ref[first],ans[first]);std::exit(2);}
    CK(musaFree(out));CK(musaFree(jobs));CK(musaFree(raw));CK(musaFree(acts));CK(musaFree(weights));
}
template<int nb>void sweep(){
    for (int n:{8,9,13,16,17,25,35,64,127,257,511})
        verify<nb,128,false>(1,n,0,5);
    for (int n:{8,15,22,49,96}) {
        verify<nb,128,false>(12,n,1,4);
        verify<nb,128,true>(12,n,2,4);
        verify<nb,256,true>(12,n,3,4);
        verify<nb,64,true>(12,n,4,4);
    }
}
extern "C" void ggml_cpu_init();
int main() {
    ggml_cpu_init();
    puts("width,outputs,experts,positions,threads,paired,mode,floats,cpu_ms,device_ms,differences,max_error");
    sweep<20>();
    sweep<9>();
}
