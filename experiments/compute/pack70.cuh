#pragma once
#include "gate70.cuh"
// One 256-element block per CTA. Keep the signed, first absolute maximum
// across all 8 warps, and match quantize_row_q8_K_ref's -127 multiplier.
__global__ void c70_pack(const float *__restrict__ gu, A *__restrict__ dest, int rows) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int i=blockIdx.x*256+tid;
    float v=c70_gate(gu[i],gu[rows*2304+i]);
    float mag=fabsf(v);
    int which=tid;
#pragma unroll
    for (int m=16;m;m>>=1) {
        float other=__shfl_xor_sync(0xffffffffu,mag,m,32);
        int idx=__shfl_xor_sync(0xffffffffu,which,m,32);
        if (other>mag || (other==mag && idx<which)) { mag=other;which=idx; }
    }
    __shared__ float maxima[8], mult;
    __shared__ int indices[8];
    const float winner=__shfl_sync(0xffffffffu,v,which&31,32);
    if (!lane) { maxima[warp]=winner;indices[warp]=which; }
    __syncthreads();
    A *out=dest+blockIdx.x;
    if (!tid) {
        int best=0;
#pragma unroll
        for(int j=1;j<8;j++) {
            const float bm=fabsf(maxima[best]),cur=fabsf(maxima[j]);
            if(cur>bm || (cur==bm && indices[j]<indices[best])) best=j;
        }
        const float a=maxima[best];
        mult=a==0.f?0.f:c70_div(-127.f,a);
        out->d=a==0.f?0.f:c70_div(1.f,mult);
    }
    __syncthreads();
    const int z=__float2int_rn(c70_mul(mult,v));
    int sum=z>127?127:z;
    out->q[tid]=(int8_t)sum;
#pragma unroll
    for(int m=8;m;m>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,m,16);
    if(!(tid&15))out->sums[tid>>4]=(int16_t)sum;
}
