extern "C" int s4_progress_graph() {return 1;}
#include "q8.mu"
#include <algorithm>
#include <vector>
#include <chrono>
#include <random>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>

namespace qtest {
using namespace s4mm;
static std::mt19937 engine(3407);
static void init(std::vector<Q>&v) {
    for(auto &q:v){
        uint16_t bits=0x1000+engine()%0x1800;
        memcpy(&q.d,&bits,2);
        for(auto& a:q.q)a=int(engine()%255)-127;
    }
}

template<int N,int M,int Blocks,int U, int Type> static void one(
    const int *w,const half *d,const A8* x,const half *s,float *out,int rows,int t,int pad,int begin,int end,int planes,musaStream_t st) {
    if(Type==0){
        int grid=(end-begin+M*Blocks-1)/(M*Blocks);
        gemv16<M,N,U,Blocks*32><<<dim3(grid,planes),Blocks*32,0,st>>>(w,d,x,s,out,rows,t,pad,begin/M);
    }else {
        constexpr int W=N==40?16:32;
        legacy<M,N,W><<<dim3(end/M,planes),W*32,0,st>>>(w,d,x,s,out,rows,t,pad);
    }
}
template<int N,int M,int Type> int test(int rows,int planes,int cut,int t){
    const int nb=N;
    int first=Type?0:cut,last=Type?cut:rows;
    if(first>=last)return 0;
    auto &a=work;
    a.init();
    int npad=pad(rows);
    std::vector<Q> host(size_t(nb)*rows*planes);
    init(host);
    auto *ww=s4_attach_q8(host.data(),nb,rows,planes);
    if(!ww){printf("NO_WEIGHTS\n");return 2;}
    int *w=(int*)ww->device_weights;
    half *ds=(half*)(w+size_t(nb)*npad*planes*8);
    int n=t*nb*planes;
    std::vector<Q> in(n);init(in);
    for (int i=0;i<n;i++){
        memcpy(a.hx+i*32,in[i].q,32);
        memcpy(a.hx+n*32+2*i,&in[i].d,2);
    }
    CK(musaMemcpy(a.gx,a.hx,34*n,musaMemcpyHostToDevice));
    const A8* acts=(const A8*)a.gx;
    const half *sc=(const half*)(a.gx+32*n);
    float *out=nullptr;
    size_t nrout=size_t(t)*planes*rows;
    CK(musaMalloc((void**)&out,nrout*sizeof(float)));
    std::vector<float> ref(nrout),z(nrout);
    auto apply=[&](int mode){
#define CALL(B,U,T) one<N,M,B,U,T>(w,ds,acts,sc,out,rows,t,npad,first,last,planes,a.st)
        if constexpr(Type==1){CALL(4,8,1);}
        else {
#define GRID(W,X,I) s26_ordered<N,W,X,I><<<dim3((last-first)/16,planes),W*32,0,a.st>>>(w,ds,acts,sc,out,rows,t,npad,first/16)
            switch(mode){
                case 0:
                    if(t>=4 && N!=256) {CALL(2,8,0);}
                    else {CALL(4,N==40?4:8,0);}
                    break;
                case 1:GRID(4,1,0);break;
                case 2:GRID(4,2,0);break;
                case 3:GRID(1,8,0);break;
                case 4:GRID(4,2,1);break;
                case 5:GRID(2,2,0);break;
                case 6:GRID(2,4,0);break;
                case 7:GRID(2,4,1);break;
            }
        }
#undef GRID
#undef CALL
    };
    CK(musaDeviceSynchronize());
    apply(0);
    CK(musaStreamSynchronize(a.st));
    CK(musaMemcpy(ref.data(),out,nrout*4,musaMemcpyDeviceToHost));
    CK(musaDeviceSynchronize());
    int failed=0;
    for (int rep=0; rep<4; ++rep) {
        for (int x : {0, 6, 7}) {
        int mode=rep==0||rep==3?x:(x==0?7:x==7?0:6);
        CK(musaMemset(out,0,nrout*4));
        CK(musaDeviceSynchronize());
        apply(mode);
        CK(musaStreamSynchronize(a.st));
        CK(musaMemcpy(z.data(),out,nrout*4,musaMemcpyDeviceToHost));
        CK(musaDeviceSynchronize());
        int neq=0;
        for(int k=0;k<t*planes;k++)for(int i=first;i<last;i++)if(memcmp(&ref[k*rows+i],&z[k*rows+i],4))++neq;
        if(neq)printf("mismatch idx=%d ref=%g current=%g probe=%g prev=%g\n",first,ref[first],z[first],z[first+1],ref[first+1]);
        failed+=neq;
        std::vector<double> m;
        for(int j=0;j<20;++j)apply(mode);
        CK(musaStreamSynchronize(a.st));
        for(int block=0;block<9;block++){
            const auto start=std::chrono::steady_clock::now();
            for(int j=0;j<15;j++)apply(mode);
            CK(musaStreamSynchronize(a.st));
            m.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/15);
        }
        std::sort(m.begin(),m.end());
        double bytes=double(last-first)*N*34*planes;
        printf("Q8 %d %d %d %d %d %d %d %.3f %.3f %.2f %d\n",rep,N,rows,planes,t,Type,mode,m[4],m[7],bytes/m[4]/1000,neq);
        fflush(stdout);
    }
    }
    CK(musaFree(out));
    ww->release(ww);
    return failed;
}
}
int main(){
 int err=0;
 for(int t:{5,3,1,2,4,6}){
   err+=qtest::test<40,16,0>(19664,1,11472,t);
   err+=qtest::test<128,16,0>(1024,8,320,t);
   err+=qtest::test<256,16,0>(5120,1,1952,t);
   err+=qtest::test<160,16,0>(4608,1,0,t);
 }
 printf("mismatches %d\n",err);
 return err?1:0;
}
