#include "twin32.cuh"
#include <random>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace s4q;
template<int NB> int test(int n,int style) {
    constexpr int nr=nPer/4/NB;
    constexpr size_t per=nPer/4;
    std::mt19937 rng(383+n);
    std::vector<Q2> w(per*n);
    std::vector<A> act(36*NB);
    std::vector<float> ref(2*n*nr),res(ref.size());
    for(auto &u:w) {
        for(auto &z:u.sc)z=rng()&255;
        for(auto &z:u.q)z=rng()&255;
        uint16_t a=0x0400+rng()%0x2bff,b=0x0400+rng()%0x2bff;
        memcpy(&u.d,&a,2);memcpy(&u.dm,&b,2);
    }
    for(auto &u:act){
        u.d=(int(rng()%1000)-500)*0.00013f;
        for(int j=0;j<16;j++) {
            u.sums[j]=0;
            for(int a=0;a<16;a++){
                const int z=int(rng()%256)-128;
                u.q[16*j+a]=z;u.sums[j]+=z;
            }
        }
    }
    Q2* raw=nullptr;A* a=nullptr;Tile16 *q=nullptr;float *dev=nullptr,*target=nullptr;
    const size_t wbytes=w.size()*sizeof(Q2),ybytes=ref.size()*4;
    CK(musaMalloc((void**)&raw,wbytes));CK(musaMalloc((void**)&q,wbytes));
    CK(musaMalloc((void**)&a,act.size()*sizeof(A)));
    CK(musaMemcpy(raw,w.data(),wbytes,musaMemcpyHostToDevice));
    CK(musaMemcpy(a,act.data(),act.size()*sizeof(A),musaMemcpyHostToDevice));
    if(!style){CK(musaMalloc((void**)&dev,ybytes));target=dev;}
    else{CK(musaHostAlloc((void**)&target,ybytes,musaHostAllocMapped));CK(musaHostGetDevicePointer((void**)&dev,target,0));}
    PageIds ids={};
    for(int i=0;i<n;i++)ids.v[i]=i;
    transform_small<<<dim3((2*nr*NB+127)/128,n),128>>>(raw,q,NB,nr,ids);
    CK(musaDeviceSynchronize());
    Batch b={};Duos32 two={};
    for(int i=0;i<n;i++){
        const int first=i,second=2*n-1-i;
        b.r[first]={i,i%6};b.r[second]={i,(i*5+9)%36};
        two.jobs[i]={i,b.r[first].x,b.r[second].x,first,second};
    }
    auto apply=[&](int v){
        switch(v) {
        case 0:tensor16<NB,128><<<dim3(nr/64,2*n),128>>>(q,a,dev,b);break;
        case 1:twin32<NB,128,1><<<dim3(nr/64,n),128>>>(q,a,dev,two);break;
        case 2:twin32<NB,64,1><<<dim3(nr/32,n),64>>>(q,a,dev,two);break;
        case 3:twin32<NB,256,1><<<dim3(nr/128,n),256>>>(q,a,dev,two);break;
        case 4:twin32<NB,128,0><<<dim3(nr/64,n),128>>>(q,a,dev,two);break;
        }
    };
    auto read=[&](float *y){
        CK(musaDeviceSynchronize());
        if(!style){CK(musaMemcpy(y,dev,ybytes,musaMemcpyDeviceToHost));}
        else memcpy(y,target,ybytes);
    };
    apply(0);read(ref.data());
    for(int v:{0,1,2,3,4,4,3,2,1,0}){
        if(!style){CK(musaMemset(dev,0x7f,ybytes));}else{memset(target,0x7f,ybytes);}
        CK(musaDeviceSynchronize());
        apply(v);read(res.data());
        int diff=0;
        for(size_t i=0;i<res.size();i++)if(memcmp(&ref[i],&res[i],4)){
            if(!diff)fprintf(stderr,"NB%d mode%d pos%lu %.8a %.8a\n",NB,v,i,ref[i],res[i]);
            ++diff;
        }
        if(diff)return diff;
        std::vector<double> samples;
        for(int i=0;i<4;i++)apply(v);
        CK(musaDeviceSynchronize());
        for(int it=0;it<7;it++){
            auto st=std::chrono::steady_clock::now();
            for(int r=0;r<12;r++)apply(v);
            CK(musaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-st).count()/12.);
        }
        std::sort(samples.begin(),samples.end());
        printf("%d,%d,%d,%d,%zu,%d,%.3f,%.3f\n",NB,n,style,v,res.size(),diff,samples[3],samples[6]);fflush(stdout);
    }
    CK(musaFree(raw)); CK(musaFree(q)); CK(musaFree(a));
    if(!style){CK(musaFree(dev));}else{CK(musaFreeHost(target));}
    return 0;
}
int main(){
    puts("blocks,pairs,mapped,mode,comparisons,differ,median_us,max_us");
    for(int dst:{0,1})for(int n:{1,3,6,10,16,25,36})
        if(test<20>(n,dst)||test<9>(n,dst))return 7;
    return 0;
}
