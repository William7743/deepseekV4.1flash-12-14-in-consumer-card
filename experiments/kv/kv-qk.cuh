#pragma once
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

// GGML uses FP32 queries against shared FP16 K/V. The four independent
// AVX-512 accumulators are reduced as (0 + 1) + (2 + 3).

// One subgroup reads a single K row for several query heads.
template<int heads, int B>
__global__ void qk_group(const half* __restrict__ bank,const float* __restrict__ q, const int* offsets,
                         float* dots,int groups,int w) {
    const int lane=threadIdx.x & 31;
    const int col=blockIdx.x*(B/32)+threadIdx.x/32;
    const int first=blockIdx.y*heads;
    if(col>=w) return;
    const int row=offsets[(first/groups)*w+col];
    if(row<0) return;
    const half *b=bank+size_t(row)*512;
    float lo[heads]={},hi[heads]={};
#pragma unroll 4
    for(int i=0;i<512;i+=64){
        const int z=i+lane;
        float a0=__half2float(b[z]),a1=__half2float(b[z+32]);
#pragma unroll
        for(int h=0;h<heads;h++){
            const float* a=q+size_t(first+h)*512;
            lo[h]=fmaf(a[z],a0,lo[h]);
            hi[h]=fmaf(a[z+32],a1,hi[h]);
        }
    }
#pragma unroll
    for(int h=0;h<heads;h++){
        float v=(lo[h]+__shfl_xor_sync(0xffffffffu,lo[h],16,32))
              +(hi[h]+__shfl_xor_sync(0xffffffffu,hi[h],16,32));
#pragma unroll
        for(int j=8;j;j>>=1)v+=__shfl_xor_sync(0xffffffffu,v,j,32);
        if(lane==0)dots[(first+h)*w+col]=v;
    }
}
