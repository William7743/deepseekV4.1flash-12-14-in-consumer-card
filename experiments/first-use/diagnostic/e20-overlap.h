#pragma once
#include <time.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
struct e20_span {uint64_t begin,end;};
struct e20_lane {
    struct e20_span read[108],compute[2600];
    int nread,ncompute;
} __attribute__((aligned(64)));
static struct e20_lane e20_lanes[32];
static int e20_tracing;
static int e20_async_flag;
static uint64_t e20_trace_start;
static uint64_t e20_clock_ns(void){
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;
}
static void e20_trace_begin(int enabled,int threads) {
    e20_tracing=enabled && threads<=32 && getenv("E20_TIMELINE");
    if(!e20_tracing)return;
    for(int k=0;k<threads;k++)e20_lanes[k].nread=e20_lanes[k].ncompute=0;
    e20_trace_start=e20_clock_ns();
}
static void e20_trace_io(uint64_t t){
    if(!t)return;
    struct e20_lane *v=e20_lanes+omp_get_thread_num();
    if(v->nread>=108)abort();
    v->read[v->nread++]=(struct e20_span){t,e20_clock_ns()};
}
static void e20_trace_dot(int ith,uint64_t t){
    if(!t)return;
    struct e20_lane *v=e20_lanes+ith;
    if(v->ncompute>=2600)abort();
    v->compute[v->ncompute++]=(struct e20_span){t,e20_clock_ns()};
}
static void e20_trace_end(int threads,int layer,int nt,int mode) {
    uint64_t end=e20_clock_ns();
    static FILE *f;
    if(!f) {
        const char *d=getenv("E20_DIR");if(!d)abort();
        char buf[1024];snprintf(buf,sizeof(buf),"%s/timeline.bin",d);
        f=fopen(buf,"wb");if(!f)abort();
    }
    uint64_t nr=0,nc=0;
    for(int i=0;i<threads;i++){nr+=e20_lanes[i].nread;nc+=e20_lanes[i].ncompute;}
    uint64_t hdr[]={e20_trace_start,end,layer,nt,nr,nc,mode};
    fwrite(hdr,sizeof(hdr),1,f);
    for(int i=0;i<threads;i++)fwrite(e20_lanes[i].read,sizeof(struct e20_span),e20_lanes[i].nread,f);
    for(int i=0;i<threads;i++)fwrite(e20_lanes[i].compute,sizeof(struct e20_span),e20_lanes[i].ncompute,f);
    if(layer==39)fflush(f);
    e20_tracing=0;
}
