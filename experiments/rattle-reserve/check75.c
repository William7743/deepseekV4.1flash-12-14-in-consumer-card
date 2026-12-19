#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <string.h>
#include <pthread.h>
#define E20_UNIT (946u*4096u)
static long long e25_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1000000LL+ts.tv_nsec/1000;
}
#include "reserve75.h"
#define CHECK(c) do {if (!(c)) {fprintf(stderr,"check failed line %d\n",__LINE__);return 1;}} while(0)
int main(void) {
    const uint64_t gb=UINT64_C(1)<<30, hi=98*gb, hard=100*gb;
    int n=0;
    for(int i=0;i<16385;i++) {
        uint64_t cur=hi-S75_MARGIN-(uint64_t)i*E20_UNIT;
        int want=i<1536?1536:i>6144?6144:i;
        CHECK(s75_capacity(1536,6144,hi,hard,cur)==want);
        CHECK(s75_capacity(1536,6144,hard,hi,cur)==want);
        ++n;
    }
    CHECK(s75_capacity(1104,6144,hi,hard,0)==1104);
    CHECK(s75_capacity(1104,6144,0,hard,gb)==1104);
    CHECK(s75_capacity(1104,6144,hi,hard,hi+1)==1104);
    CHECK(s75_capacity(1104,6145,hi,hard,gb)==1104);
    const int m=S75_BASE+2;
    const size_t len=(size_t)m*E20_UNIT;
    unsigned char *p=mmap(NULL,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    CHECK(p!=MAP_FAILED);
    for(int k=0;k<8;k++) {
        s75_open(p,S75_BASE,1);
        CHECK(!s75.enabled);
        s75_open(p,m,k%2);
        CHECK(s75.enabled && s75.cap==m);
        unsigned char *data=p+(size_t)S75_BASE*E20_UNIT;
        memset(data,0x35+k,2*E20_UNIT);
        CHECK(s75_unused(m-1)==-1);
        for(int j=0;j<m;j++) CHECK(s75_unused(m)==j);
        CHECK(s75_unused(m)==-1 && s75.scans==1);
        s75_close();
        CHECK(!s75.enabled && !s75.started && s75_unused(m)==-1 && !s75.error);
        for(unsigned j=0;j<2*E20_UNIT;j+=4096)CHECK(data[j]==0x35+k);
        CHECK(!madvise(p,len,MADV_DONTNEED));
        CHECK(data[0]==0);
    }
    CHECK(!munmap(p,len));
    printf("PASS bounds=%d epochs=8 slots=%d\n",n*2+4,8*m);
    return 0;
}
