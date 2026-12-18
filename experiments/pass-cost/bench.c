// Standalone CPU-only benchmark. Each measurement uses the same input bytes
// and job sizes for both arms. The driver reverses the order on odd trials.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif
#include "s4-many.h"
#include "pc-kernel.h"
#include "pc-dense-control.h"
#include "pc-dense.h"
#define ASSERT(c) do{if(!(c)){fprintf(stderr,"failed at %d\n",__LINE__);exit(3);}}while(0)

static uint32_t state=0x71e81u;
static uint32_t random_word(void) {
    state^=state<<13;state^=state>>17;state^=state<<5;return state;
}
static uint64_t stamp(void) {
#ifdef _WIN32
    LARGE_INTEGER a,b;
    QueryPerformanceCounter(&a); QueryPerformanceFrequency(&b);
    return (uint64_t)(a.QuadPart/b.QuadPart)*1000000000ull+
           (uint64_t)(a.QuadPart%b.QuadPart)*1000000000ull/b.QuadPart;
#else
    struct timespec tv; clock_gettime(CLOCK_MONOTONIC,&tv);
    return (uint64_t)tv.tv_sec*1000000000ull+tv.tv_nsec;
#endif
}
static uint8_t *alloc_aligned(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n,64);
#else
    void *q=NULL; return posix_memalign(&q,64,n)==0?q:NULL;
#endif
}
static void release_aligned(void *p){
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}
static float scale32(void) {
    return (random_word()&1?1.f:-1.f)*(1+random_word()%255)*.000043f;
}
static uint16_t scale16(void){return (uint16_t)(0x900u+random_word()%0x1600u);}
static void fill(uint8_t *w,size_t bytes,int dense){
    for(size_t i=0;i<bytes;i+=4){
        uint32_t z=random_word();memcpy(w+i,&z,4);
    }
    if(dense){
        for(size_t i=0;i<bytes;i+=576)for(int j=0;j<16;j++) {
            float f=scale32();memcpy(w+i+4*j,&f,4);
        }
    }else{
        for(size_t i=0;i<bytes;i+=84) {
            uint16_t d[2]={scale16(),scale16()};memcpy(w+i+80,d,4);
        }
    }
}
static void activate(uint8_t *act,int blocks,int width,int dense) {
    for(int i=0;i<width*blocks;i++){
        if(dense){
            block_q8_0 *p=(block_q8_0*)act+i;
            p->d=scale16();
            for(int k=0;k<32;k++)p->qs[k]=(int8_t)(random_word()>>24);
        }else{
            uint8_t *p=act+i*292;
            float f=scale32();memcpy(p,&f,4);
            for(int j=0;j<16;j++){
                int16_t sum=0;
                for(int k=0;k<16;k++){
                    int8_t a=(int8_t)(random_word()>>24);
                    p[4+16*j+k]=(uint8_t)a;sum+=a;
                }
                memcpy(p+260+2*j,&sum,2);
            }
        }
    }
}

#if defined(__GNUC__)
#define PC_NOINLINE __attribute__((noinline,noclone))
#else
#define PC_NOINLINE
#endif
static PC_NOINLINE void dense_reference(const uint8_t *w, const block_q8_0 *act, float *dst,
                                        int groups,int width,size_t stride){
    switch(width){
#define PC_REF(n) case n:s4_multi16(w,act,dst,40,groups,n,stride);break
        PC_REF(1);PC_REF(2);PC_REF(3);PC_REF(4);PC_REF(5);PC_REF(6);
#undef PC_REF
        default:abort();
    }
}
static PC_NOINLINE void dense_candidate(const uint8_t *w,const block_q8_0 *act,float *dst,int groups,int width,size_t stride){
    pc_dense_run(w,act,dst,40,groups,width,stride);
}
static PC_NOINLINE void q2_reference(const uint8_t *w,const uint8_t *const *x,float *const *y,int rows,int blocks,int width){
    s4_vnni_many(w,x,y,rows,blocks,width);
}
static PC_NOINLINE void q2_candidate(const uint8_t *w,const uint8_t *const *x,float *const *y,int rows,int blocks,int width){
    pc_many(w,x,y,rows,blocks,width);
}
static uint32_t volatile sink;
static uint64_t timing(int candidate,int shape,int wd,int width,int blocks,int rows,
                       int items,int repeats,int start,const uint8_t *w,size_t bytes,const uint8_t *a,
                       float *out,size_t stride){
    const uint8_t *x[6];float *dst[6];
    for(int k=0;k<width;k++){
        x[k]=a+k*blocks*(shape==2?34:292);
        dst[k]=out+k*stride;
    }
    uint64_t begin=stamp();
    int item=start;
    for(int r=0;r<repeats;r++){
        const uint8_t *u=w+(size_t)item*bytes;
        if(shape==2) {
            const block_q8_0 *q=(const block_q8_0*)a;
            if(candidate)dense_candidate(u,q,out,wd,width,stride);
            else dense_reference(u,q,out,wd,width,stride);
        } else if(candidate)q2_candidate(u,x,dst,rows,blocks,width);
        else q2_reference(u,x,dst,rows,blocks,width);
        if(++item>=items)item=0;
        __asm__ volatile("":::"memory");
    }
    uint64_t elapsed=stamp()-begin;
    uint32_t t;memcpy(&t,out,4);sink^=t;
    return elapsed;
}
static void cell(int shape,int ng,int width,int stream,int trials,int mib){
    const int dense=shape==2;
    const int blocks=dense?40:(shape==1?9:20);
    const int rows=dense?ng*16:(shape==1?160:72);
    const size_t bytes=dense?(size_t)ng*40*576:(size_t)rows*blocks*84;
    const int items=stream?(int)((32u*1024u*1024u+bytes-1)/bytes):1;
    const int passes=(int)(((size_t)mib*1024*1024+bytes-1)/bytes);
    const size_t stride=rows+16;
    size_t out_bytes=6*stride*4;
    const int misalign=dense?0:32;
    uint8_t *memory=alloc_aligned(items*bytes+64);
    uint8_t *act=alloc_aligned((size_t)blocks*width*292);
    float *a=(float*)alloc_aligned(out_bytes), *b=(float*)alloc_aligned(out_bytes);
    ASSERT(memory && act && a && b);
    uint8_t *w=memory+misalign;
    fill(w,items*bytes,dense);
    activate(act,blocks,width,dense);
    memset(a,0x43,out_bytes);memset(b,0x43,out_bytes);
    for(int k=0;k<items;k++){
        for(int arm=0;arm<2;arm++)
            timing(arm,shape,ng,width,blocks,rows,items,1,k,w,bytes,act,arm?b:a,stride);
        ASSERT(!memcmp(a,b,out_bytes));
    }
    for(int rep=0;rep<trials;rep++){
        int first=(rep+shape+width+stream)&1;
        int origin=(int)((size_t)rep*71%items);
        uint64_t t[2];
        for(int j=0;j<2;j++) {
            int mode=first^j;
            t[mode]=timing(mode,shape,ng,width,blocks,rows,items,passes,origin,w,bytes,act,mode?b:a,stride);
        }
        ASSERT(!memcmp(a,b,out_bytes) && t[0]>0 && t[1]>0);
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%llu,%llu\n",
               dense?"q8":(shape?"down":"gate"),blocks,rows,width,stream,rep,first,items,bytes,passes,
               (unsigned long long)t[0],(unsigned long long)t[1]);
    }
    fflush(stdout);
    release_aligned(memory);release_aligned(act);release_aligned(a);release_aligned(b);
}
int main(int argc,char **argv){
    const int trials=argc>1?atoi(argv[1]):4;
    const int mib=argc>2?atoi(argv[2]):16;
    const int group=argc>3?atoi(argv[3]):0;
    if(argc>4)state=(uint32_t)strtoul(argv[4],NULL,10);
    ASSERT(state && trials>0 && trials<=64 && mib>0 && mib<=256 && group>=0 && group<=2);
#ifdef _WIN32
    DWORD_PTR cpus,system;
    ASSERT(GetProcessAffinityMask(GetCurrentProcess(),&cpus,&system));
    const DWORD_PTR core=(cpus&((DWORD_PTR)1<<2))?((DWORD_PTR)1<<2):(cpus&(-cpus));
    ASSERT(SetThreadAffinityMask(GetCurrentThread(),core));
#endif
    puts("kernel,blocks,rows,width,stream,rep,first,items,bytes,passes,baseline_ns,candidate_ns");
    for(int stream=0;stream<=1;stream++)for(int width=1;width<=6;width++){
        if(group!=2){
            cell(0,0,width,stream,trials,mib);
            cell(1,0,width,stream,trials,mib);
        }
        if(group!=1)cell(2,78,width,stream,trials,mib);
    }
    return 0;
}