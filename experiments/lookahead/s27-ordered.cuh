#pragma once
// The input tail uses a single floating point accumulator per output. Split
// the integer dots across warps, then replay scaled FMAs in block order.
namespace s4mm {
template<int NB, int WARPS, int STRIP, int KIND>
__global__ void s26_ordered(const int *__restrict__ weights, const half *__restrict__ ds,
                const A8 *__restrict__ act, const half *__restrict__ sx,
                float *y,int nr,int t,int npad,int start) {
    constexpr int T=WARPS*32, K=WARPS*STRIP;
    static_assert(NB%K==0 && 4%WARPS==0, "invalid shape");
    const int tid=threadIdx.x;
    const int lane=tid%32, mi=tid/32, r=lane/8, c=lane%8;
    const int tile=start+blockIdx.x;
    const int base=(blockIdx.y*(npad/16)+tile)*NB;
    const int ai=(blockIdx.y*t+((lane/4)<t?lane/4:0))*NB;
    const int di=(blockIdx.y*t+(c<t?c:0))*NB;
    __shared__ int sums[K][128];
    __shared__ float factors[K][128];
    float v[4/WARPS]={};
    const int address=tid;
    for(int first=0;first<NB;first+=K) {
#pragma unroll
        for (int un=0;un<STRIP;un++) {
            const int index=un*WARPS+mi, k=first+index;
            int a0[2],a1[2];
            const int *src=weights+(base+k)*128+lane*2;
            __builtin_memcpy(a0,src,8);
            __builtin_memcpy(a1,src+64,8);
            int x0=act[ai+k].v[lane%4],x1=act[ai+k].v[lane%4+4];
            half scales[4];
            __builtin_memcpy(scales,ds+(base+k)*16+r*4,8);
            const float d=__half2float(sx[di+k]);
            fragment<matrix_a,16,8,16,signed char,row_major> a;
            fragment<matrix_b,16,8,16,signed char,col_major> b;
            fragment<accumulator,16,8,16,int> u;
            fill_fragment(u,0);
            __builtin_memcpy(a.x,a0,8);
            __builtin_memcpy(b.x,&x0,4);
            mma_sync(u,a,b,u);
            __builtin_memcpy(a.x,a1,8);
            __builtin_memcpy(b.x,&x1,4);
            mma_sync(u,a,b,u);
#pragma unroll
            for(int j=0;j<4;j++){
                sums[index][32*j+lane]=u.x[j];
                factors[index][32*j+lane]=d*__half2float(scales[j]);
            }
        }
        __syncthreads();
#pragma unroll
        for(int j=0;j<4/WARPS;j++) {
            const int a=address+j*T;
#pragma unroll
            for(int k=0;k<K;k++)
                v[j]=fmaf(factors[k][a],float(sums[k][a]),v[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<4/WARPS;j++){
        const int a=address+j*T;
        if constexpr(KIND==0) {
            const int row=tile*16+(a/8)%4+(a/32)*4;
            if(row<nr && a%8<t)y[(blockIdx.y*t+a%8)*nr+row]=v[j];
        } else {
            factors[0][a]=v[j];
        }
    }
    if constexpr(KIND==1) {
        __syncthreads();
        for (int e=tid; e<16*t; e+=T) {
            const int rr=e%16,tok=e/16;
            const int lane=(rr%4)*8+tok+(rr/4)*32;
            if(tile*16+rr<nr)y[(blockIdx.y*t+tok)*nr+tile*16+rr]=factors[0][lane];
        }
    }
}
}
