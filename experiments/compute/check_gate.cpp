// CPU-only check on the machine whose libm is used for the reference GLU.
#define C70_HOST 1
#include "gate70.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(){
    const int n=1<<21;
    std::mt19937 rng(704463);
    int diff=0;
    for(int j=0;j<n;j++) {
        float x,y;
        if (j%4==0) x=(int(rng()%27000001)-22500000)*0x1p-18f;
        else x=int32_t(rng())*0x1p-29f;
        y=int32_t(rng())*0x1p-27f;
        if (j%4096==1)x=0.f;
        if (j%4096==2)x=-94.f;
        const float g=std::min(x,10.f),u=std::max(-10.f,std::min(10.f,y));
        float ref=(g/(1.f+expf(-g)))*u, out=c70_gate(x,y);
        if(std::memcmp(&out,&ref,4)!=0) {
            if(diff<3)std::printf("delta x=%a u=%a ref=%a out=%a\n",x,y,ref,out);
            ++diff;
        }
    }
    std::printf("gates=%d mismatches=%d\n",n,diff);
    return diff!=0;
}
