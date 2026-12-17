// Exact hints for selected blocks. Never examine or change future router choices.
#pragma once
#include <stdint.h>
#include <unistd.h>
#include <sys/mman.h>

static inline void e20_hint_pages(const void *base,size_t bytes,int expert,size_t part) {
    const uintptr_t p=(uintptr_t)base+(size_t)expert*bytes;
    const uintptr_t lo=p&~(uintptr_t)4095;
    const size_t np=(p-lo+bytes+4095)/4096;
    const size_t first=part*512;
    if(first>=np)return;
    const size_t len=np-first>512?512:np-first;
    unsigned char flags[512];
    uintptr_t ptr=lo+first*4096;
    if(mincore((void*)ptr,4096*len,flags))return;
    size_t i=0;
    while(i<len&&(flags[i]&1))i++;
    if(i<len) (void)madvise((void*)(ptr+4096*i),(len-i)*4096,MADV_WILLNEED);
}
static void e20_draft_io(const void *w, const struct ggml_tensor *ids, size_t bytes,
                         int n, int width, int count, int ith, int nth) {
    if(n*width>64 || count!=128 || bytes!=6266880 || sysconf(_SC_PAGESIZE)!=4096)return;
    const int segments=(int)((bytes+4095+2097151)/2097152);
    int experts[64]={0},num=0;
    for(int j=0;j<n*width;j++) {
        int32_t e;
        memcpy(&e,(const char*)ids->data+(j/n)*ids->nb[1]+(j%n)*ids->nb[0],sizeof(e));
        if(e<0||e>=count)continue;
        int k=0;
        while(k<num && experts[k]!=e)k++;
        if(k==num)experts[num++]=e;
    }
    for(int j=ith;j<num*segments;j+=nth)e20_hint_pages(w,bytes,experts[j/segments],j%segments);
}
// The address of the immutable down matrix is remembered only for the same
// layer and gate mapping in this single-process, single-target configuration.
struct e20_projection{const void *gate; const void *down;};
static struct e20_projection e20_weights[40];
static void e20_stream(const void *gate,const void *up,const void *down,
                       const int *active,int n,int ith,int nth){
    const void *weights[3]={gate,up,down};
    const int nprojs=down?3:2;
    for (int j=ith;j<n*nprojs*2;j+=nth) {
        const int id=j/(nprojs*2),proj=(j/2)%nprojs;
        e20_hint_pages(weights[proj],3870720,active[id],j%2);
    }
}
