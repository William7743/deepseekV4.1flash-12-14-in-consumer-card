#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>
#include <time.h>
#include <fenv.h>
typedef struct {float d; int8_t qs[256]; int16_t bsums[16];} block_q8_K;
extern void quantize_row_q8_K_ref(const float *, void *, int64_t);
enum {GGML_TYPE_Q8_K=0};
struct s44_trait {void (*from_float)(const float*,void*,int64_t);};
static const struct s44_trait type_traits_cpu[]={{quantize_row_q8_K_ref}};
#include "s44-pack.h"
static uint64_t ticks(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return 1000000000ULL*ts.tv_sec+ts.tv_nsec; }
static uint32_t state=1441;
static uint32_t mix44(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
int main(void){
 static float x[5120];static unsigned char a[20*292],b[20*292];
 int lens[]={256,512,2304,5120};
 unsigned long long checked=0;
 for(int round=0;round<2;round++){
    if(fesetround(round?FE_DOWNWARD:FE_TONEAREST))return 3;
    for(int i=0;i<4096;i++){
        int n=lens[i%4];
        float scale=ldexpf(1.f,(int)(mix44()%120)-60);
        for(int k=0;k<n;k++)x[k]=scale*(((int)(mix44()%32767)-16384)/8192.f);
        for(int j=0;j<n;j+=256){
            if(i%7==0){x[j+5]=-4.f*scale;x[j+12]=4.f*scale;}
            if(i%7==1){x[j+6]=4.f*scale;x[j+226]=-4.f*scale;}
            if(i%7==2){x[j]=127.f;for(int k=1;k<256;k++)x[j+k]=((k%127)-63)+.5f;}
            if(i%7==3){memset(x+j,0,sizeof(float)*256);}
            if(i%7==4){x[j]=-127.f;for(int k=1;k<256;k++)x[j+k]=nextafterf((k%127)-63+.5f,k&1?127.f:-127.f);}
        }
        memset(a,0,sizeof(a));memset(b,0,sizeof(b));
        quantize_row_q8_K_ref(x,a,n);s44_pack(x,b,n);
        if(memcmp(a,b,n/256*292)){fprintf(stderr,"difference at mode %d iteration %d\n",round,i);return 1;}
        checked+=n/256;
    }
 }
 fesetround(FE_TONEAREST);
 printf("elements,round,variant,blocks_checked,ns_per_row\n");
 for(int i=0;i<5120;i++)x[i]=(((int)(mix44()%32767)-16384)/8192.f);
 for(int q=2;q<=3;q++)for(int r=0;r<8;r++)for(int j=0;j<2;j++){
    int mode=(j+r)%2,n=lens[q];const int times=2000;
    uint64_t start=ticks();
    for(int i=0;i<times;i++){
        if(mode)s44_pack(x,b,n);
        else quantize_row_q8_K_ref(x,b,n);
        __asm__ volatile("":::"memory");
    }
    uint64_t elapsed=ticks()-start;
    printf("%d,%d,%d,%llu,%.3f\n",n,r,mode,checked,(double)elapsed/times);
 }
}
