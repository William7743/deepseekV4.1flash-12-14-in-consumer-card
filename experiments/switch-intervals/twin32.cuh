#pragma once
#include "tensor-q2.cuh"
namespace s4q {
// One physical expert, two distinct activation vectors, arbitrary original
// result indices. The two inputs need not be neighbors in the route list.
struct Duo32 {
    int slot, x, z, y0, y1;
};
struct Duos32 { Duo32 jobs[36]; };
template<int nb,int B,int Style=1>
__device__ __forceinline__ void paired32(const Tile16 *__restrict__ q,const A *__restrict__ x,float *y,const Duos32 &jobs,int off) {
    constexpr int nr=nPer/4/nb;
    const int l=threadIdx.x%32, tile=blockIdx.x*(B/32)+threadIdx.x/32;
    const int row=l/8, part=l%4, group=l/4, lane=l%8;
    const Duo32 job=jobs.jobs[blockIdx.y-off];
    const uint64_t pos=(uint64_t(job.slot)*(nr/16)+tile)*nb;
    // The MMA's B-operand lanes and its output lanes have different layouts.
    const A *bx=x+(group<4?job.x:job.z)*nb;
    const A *ax=x+(lane<4?job.x:job.z)*nb;
    float v[2][4]={};
#pragma unroll 1
    for(int k=0;k<nb;k++) {
        const Tile16 &w=q[pos+k];
        const A &a=ax[k], &b=bx[k];
        fragment<matrix_a,16,8,16,signed char,row_major> aa;
        fragment<matrix_b,16,8,16,signed char,col_major> bb;
        fragment<accumulator,16,8,16,int> c[2];
        fill_fragment(c[0],0);
        fill_fragment(c[1],0);
        int2 dd,dm;
        __builtin_memcpy(&dd,w.d[row],8);
        __builtin_memcpy(&dm,w.dm[row],8);
#pragma unroll
        for(int h=0;h<4;h++){
            int raw[2];
            uint16_t sc[2];
            __builtin_memcpy(raw,&w.q[h][l],8);
            __builtin_memcpy(sc,w.sc[h][group],4);
#pragma unroll
            for(int j=0;j<4;j++){
                int z[2];
#pragma unroll
                for(int rr=0;rr<2;rr++)
                    z[rr]=((raw[rr]>>(2*j))&0x03030303)*((sc[rr]>>(4*j))&15);
                const int i=8*(h/2)+(h&1)+2*j;
                int act;
                __builtin_memcpy(&act,b.q+16*i+part*4,4);
                if ((group&3)!=part) act=0;
                __builtin_memcpy(aa.x,z,8);
                __builtin_memcpy(bb.x,&act,4);
                // Preserve the baseline's two groups of four columns, but
                // make both half-tiles productive on every instruction.
                mma_sync(c[h&1],aa,bb,c[h&1]);
            }
        }
#pragma unroll
        for(int u=0;u<2;u++){
            const int pos8=part+4*u;
            const int bits=w.mn[row*8+pos8];
            const int lsum=a.sums[2*pos8],hsum=a.sums[2*pos8+1];
#pragma unroll
            for(int j=0;j<4;j++){
                const int m=((const unsigned char*)&bits)[j];
                int neg=(m&15)*lsum+(m>>4)*hsum;
                float d=a.d*__half2float(((half*)&dd)[j]);
                float md=-a.d*__half2float(((half*)&dm)[j]);
                v[u][j]=fmaf(md,float(neg),v[u][j]);
                v[u][j]=fmaf(d,float(c[u].x[j]),v[u][j]);
            }
        }
    }
    float picked=0.f;
#pragma unroll
    for(int j=0;j<4;j++){
        // The old 8-lane xor reductions used offsets 4, 2, 1 in that order.
        float f=v[0][j]+v[1][j];
        f+=__shfl_xor_sync(0xffffffffu,f,2,4);
        f+=__shfl_xor_sync(0xffffffffu,f,1,4);
        if constexpr(Style==0){
            if(!part)y[(lane<4?job.y0:job.y1)*nr+tile*16+row+4*j]=f;
        }else{
            const float z=__shfl_sync(0xffffffffu,f,(l%4)*8+4*(l/16),32);
            if((l%16)/4==j)picked=z;
        }
    }
    if constexpr(Style!=0)y[(l<16?job.y0:job.y1)*nr+tile*16+l%16]=picked;
}
template<int nb,int B,int Style=1>
__global__ void twin32(const Tile16 *__restrict__ q,const A *__restrict__ x,float *y,Duos32 jobs) {
    paired32<nb,B,Style>(q,x,y,jobs,0);
}
template<int nb,int B>
__global__ void mixed32(const Tile16 *__restrict__ q,const A *__restrict__ x,float *y,Batch b,Duos32 jobs,int ns) {
    constexpr int nr=nPer/4/nb;
    if(int(blockIdx.y)<ns)one32<nb,B>(q,x,y,b);
    else paired32<nb,B,1>(q,x,y+ns*nr,jobs,ns);
}
} // namespace s4q
