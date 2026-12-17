#pragma once
#include "tensor-q2.cuh"

// A whole expert shares each decoded 16-row fragment across up to eight
// independently routed tokens. Match the per-block integer sums and the
// two fused FP32 updates of the x86 AVX-512 tiled path.
namespace s4g {
using namespace mtmusa::wmma;
struct Group {
    int slot, first, count, x[8];
};
template <int nb, int B, bool paired>
__global__ void grouped(const s4q::Tile16 *__restrict__ q,const A *__restrict__ x,
                        float *__restrict__ y,const Group *__restrict__ jobs) {
    constexpr int nr=nPer/4/nb;
    const int l=threadIdx.x%32, tile=blockIdx.x*(B/32)+threadIdx.x/32;
    const int row=l/8, lane=l%8, part=l%4, group=l/4;
    const Group &job=jobs[blockIdx.y];
    const int first=job.first;
    const int valid=job.count;
    const int64_t pos=(int64_t(job.slot)*(nr/16)+tile)*nb;
    // The MMA input uses groups of four lanes. Its output uses groups
    // of eight. Both selections repeat a valid row in tail fragments.
    const A *bx=x+job.x[group]*nb;
    const A *ax=x+job.x[lane]*nb;
    float v[4]={};
#pragma unroll 1
    for (int k=0;k<nb;k++) {
        const A &b=bx[k], &a=ax[k];
        const auto &w=q[pos+k];
        fragment<matrix_a,16,8,16,signed char,row_major> aa;
        fragment<matrix_b,16,8,16,signed char,col_major> bb;
        fragment<accumulator,16,8,16,int> c;
        fill_fragment(c,0);
        int bits=w.mn[l];
        int2 dd,dm;
        __builtin_memcpy(&dd,w.d[row],8);
        __builtin_memcpy(&dm,w.dm[row],8);
#pragma unroll
        for (int h=0;h<4;h++) {
            int raw[2];
            uint16_t sc[2];
            __builtin_memcpy(raw,&w.q[h][l],8);
            __builtin_memcpy(sc,w.sc[h][group],4);
#pragma unroll
            for (int j=0;j<4;j++) {
                int z[2];
#pragma unroll
                for (int r=0;r<2;r++)
                    z[r]=((raw[r]>>(2*j))&0x03030303)*((sc[r]>>(4*j))&15);
                const int i=8*(h/2)+(h&1)+2*j;
                __builtin_memcpy(&aa.x[0],z,8);
                __builtin_memcpy(&bb.x[0],b.q+16*i+4*part,4);
                mma_sync(c,aa,bb,c);
            }
        }
        int neg[4]={};
#pragma unroll
        for (int u=0;u<8;u++) {
            int pair;
            __builtin_memcpy(&pair,a.sums+u*2,4);
            unsigned mn=__shfl_sync(0xffffffffu,bits,u,8);
#pragma unroll
            for (int j=0;j<4;j++) {
                const int m=(mn>>(j*8))&255;
                if constexpr (paired)
                    neg[j]=__dp2a_lo(pair,(m&15)|((m&240)<<4),neg[j]);
                else
                    neg[j]+=(m&15)*a.sums[2*u]+(m>>4)*a.sums[2*u+1];
            }
        }
#pragma unroll
        for (int j=0;j<4;j++) {
            const float d=__half2float(((half*)&dd)[j]);
            const float dmin=__half2float(((half*)&dm)[j]);
            const float f=fmaf(-dmin,float(neg[j]),d*float(c.x[j]));
            v[j]=fmaf(f,a.d,v[j]);
        }
    }
    if (lane<valid) {
#pragma unroll
        for (int j=0;j<4;j++) y[(first+lane)*nr+tile*16+row+4*j]=v[j];
    }
}
} // namespace s4g
