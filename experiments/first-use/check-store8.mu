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

namespace s4mm {
template <int M, int nb, int W>
__global__ void contiguous(const int *__restrict__ weights, const half *__restrict__ ds, const A8 *__restrict__ act,
                       const half *__restrict__ sx, float *y, int nr, int t, int npad) {
    constexpr int R = M / 4;
    const int l = threadIdx.x % 32;
    const int tile = blockIdx.x;
    const int p0 = threadIdx.x / 32;
    const int row = l / 8, col = l % 8;
    const int et = (blockIdx.y * (npad / M) + tile) * nb;
    float v[R] = {};
    const int ai = (blockIdx.y * t + ((l / 4) < t ? l / 4 : 0)) * nb;
    const int xi = (blockIdx.y * t + (col < t ? col : 0)) * nb;
#pragma unroll 2
    for (int i = p0; i < nb; i += W) {
        int p = (et + i) * M * 8 + l * (M / 8);
        int a0[M / 8], a1[M / 8];
        __builtin_memcpy(a0, weights + p, M / 2);
        __builtin_memcpy(a1, weights + p + M * 4, M / 2);
        const auto &aa = act[ai + i];
        int x0 = aa.v[l % 4], x1 = aa.v[l % 4 + 4];
        const float dx = __half2float(sx[xi + i]);
        fragment<matrix_a, M, 8, 16, signed char, row_major> a;
        fragment<matrix_b, M, 8, 16, signed char, col_major> b;
        fragment<accumulator, M, 8, 16, int> c;
        fill_fragment(c, 0);
        __builtin_memcpy(&a.x[0], a0, M / 2);
        __builtin_memcpy(&b.x[0], &x0, 4);
        mma_sync(c, a, b, c);
        __builtin_memcpy(&a.x[0], a1, M / 2);
        __builtin_memcpy(&b.x[0], &x1, 4);
        mma_sync(c, a, b, c);
        half bits[R];
        __builtin_memcpy(bits, ds + (et + i) * M + row * R, sizeof(bits));
#pragma unroll
        for (int j = 0; j < R; j++)
            v[j] = fmaf(dx * __half2float(bits[j]), float(c.x[j]), v[j]);
    }
    __shared__ float parts[W][M * 8 + 1];
    __shared__ float gathered[M*6];
#pragma unroll
    for (int j = 0; j < R; j++)
        parts[p0][j * 32 + l] = v[j];
    __syncthreads();
    const int sub = threadIdx.x % W;
    for (int idx = threadIdx.x / W; idx < M * t; idx += 32) {
        int tok = idx / M, rr = idx % M, slot = rr / 4 * 32 + (rr % 4) * 8 + tok;
        float s = parts[sub][slot];
#pragma unroll
        for (int m = W / 2; m; m >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, m, W);
        if (sub == 0)
            gathered[idx] = s;
    }
    __syncthreads();
    // Commit complete output rows to the host-visible buffer.
    const int index=threadIdx.x;
    if(index<M*t){
        const int tok=index/M,rr=index%M;
        y[(blockIdx.y*t+tok)*nr+tile*M+rr]=gathered[index];
    }
}


}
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
        if constexpr(Type==2) contiguous<M,N,W><<<dim3(end/M,planes),W*32,0,st>>>(w,d,x,s,out,rows,t,pad);
        else legacy<M,N,W><<<dim3(end/M,planes),W*32,0,st>>>(w,d,x,s,out,rows,t,pad);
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
    if(nrout>work.cap)abort();out=work.gy;
    std::vector<float> ref(nrout),z(nrout);
    auto apply=[&](int mode){
#define CALL(B,U,T) one<N,M,B,U,T>(w,ds,acts,sc,out,rows,t,npad,first,last,planes,a.st)
        if constexpr(Type==1){if(mode==0) { CALL(4,8,1); } else { CALL(4,8,2); }}
        else {
            switch(mode){
              case 0:CALL(4,N==40?4:8,0);break;
              case 1:CALL(1,8,0);break;
              case 2:CALL(2,8,0);break;
              case 3:CALL(8,8,0);break;
              case 4:CALL(4,4,0);break;
              case 5:CALL(4,16,0);break;
              case 6:CALL(2,16,0);break;
              default:abort();
            }
        }
#undef CALL
    };
    CK(musaDeviceSynchronize());
    apply(0);
    CK(musaStreamSynchronize(a.st));
    memcpy(ref.data(),work.hy,nrout*4);
    CK(musaDeviceSynchronize());
    int failed=0;
    for(int mode=0;mode<(Type?2:0);mode++){
        memset(work.hy,0,nrout*4);
        CK(musaDeviceSynchronize());
        apply(mode);
        CK(musaStreamSynchronize(a.st));
        memcpy(z.data(),work.hy,nrout*4);
        CK(musaDeviceSynchronize());
        int neq=0;
        for(int k=0;k<t*planes;k++)for(int i=first;i<last;i++)if(memcmp(&ref[k*rows+i],&z[k*rows+i],4))++neq;
        if(neq)printf("mismatch idx=%d ref=%g current=%g probe=%g prev=%g\n",first,ref[first],z[first],z[first+1],ref[first+1]);
        failed+=neq;
        std::vector<double> m;
        for(int block=0;block<9;block++){
            const auto start=std::chrono::steady_clock::now();
            for(int j=0;j<15;j++)apply(mode);
            CK(musaStreamSynchronize(a.st));
            m.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/15);
        }
        std::sort(m.begin(),m.end());
        double bytes=double(last-first)*N*34*planes;
        printf("Q8 %d %d %d %d %d %d %.3f %.3f %.2f %d\n",N,rows,planes,t,Type,mode,m[4],m[7],bytes/m[4]/1000,neq);
        fflush(stdout);
    }

    ww->release(ww);
    return failed;
}
}
int main(){
    int err=0;
    for(int t:{5,3,6,4,2,1}){
#define TEST(N,M,R,G,C) err+=qtest::test<N,M,1>(R,G,C,t)
        TEST(128,16,1024,8,320);
        TEST(256,16,5120,1,1952);
        TEST(40,16,19664,1,11472);


        if(t==5){err+=qtest::test<160,32,1>(129280,1,129280,t);}
#undef TEST
    }
    printf("mismatches %d\n",err);
    return err?1:0;
}
