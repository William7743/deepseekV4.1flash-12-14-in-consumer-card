#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "vector70.h"

static unsigned rng=342099;
static unsigned random32(void){
    rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
    return rng;
}
static inline long long now(void){
    struct timespec v;clock_gettime(CLOCK_MONOTONIC,&v);
    return v.tv_sec*1000000000LL+v.tv_nsec;
}
#define ROW 2304
static float a[ROW],b[ROW],r[ROW],y[ROW];
__attribute__((noinline)) static void reference(void) {
    for(int i=0;i<ROW;i++){
        float g=a[i]<10?a[i]:10;
        float u=b[i]>10?10:(b[i]<-10?-10:b[i]);
        r[i]=(g/(1.f+expf(-g)))*u;
    }
}
int main(void){
    if(!__builtin_cpu_supports("avx512dq"))return 2;
    int bad=0;
    long long elapsed[2]={0,0};
    for(int t=0;t<2048;t++){
        for(int i=0;i<ROW;i++){
            a[i]=(int32_t)random32()*(i%32==0?0x1p-24f:0x1p-28f);
            b[i]=(int32_t)random32()*0x1p-27f;
        }
        a[0]=0;a[1]=-0.f;a[2]=-90.;a[3]=10.f;a[4]=1e-7f;
        for(int j=0;j<2;++j){
            int v=(j^t)&1;
            long long start=now();
            if(v){if(!c70_clamped(y,a,b,ROW))return 3;}
            else reference();
            elapsed[v]+=now()-start;
        }
        if(memcmp(y,r,sizeof(r))) {
            for(int k=0;k<ROW;k++) if(memcmp(y+k,r+k,4)){
                if(!bad)printf("difference input=%a up=%a ref=%a got=%a\n",a[k],b[k],r[k],y[k]);
                ++bad;
            }
        }
    }
    a[7]=NAN;
    if(c70_clamped(y,a,b,ROW) || c70_clamped(y,a,b,ROW-1))return 4;
    printf("C70 CPU values=%d different=%d scalar_ns=%lld vector_ns=%lld\n",
           ROW*2048,bad,elapsed[0],elapsed[1]);
    return bad!=0;
}
