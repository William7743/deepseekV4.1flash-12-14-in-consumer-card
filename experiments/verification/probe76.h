#pragma once
// Diagnostic only. Clock timestamps taken on the graph leader are nested.
// Its barrier wait can include work performed by peers.
#include <time.h>
#include <stdint.h>
struct timer76 {
    int active;
    int width;
    uint64_t graph, node, sum[12], count[12], at_barrier, waits, visits;
    uint64_t route_start, work_begin, issued, work_end, joined, complete;
    uint64_t route_work, route_entry, route_issue, route_join, route_barrier, route_idle;
    uint64_t groups, single, rows, flags, prepack, batches;
    unsigned walked;
};
static _Thread_local struct timer76 vclock;
static inline uint64_t ns76(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static void report76(void) {
    struct timer76 *v=&vclock;
    if(!v->active || !v->width)return;
    uint64_t wall=ns76()-v->graph;
    fprintf(stderr,"P76 w=%d graph=%llu route=%llu qb=%llu ab=%llu router=%llu "
                  "mat=%llu attn=%llu hc=%llu norm=%llu shared=%llu other=%llu "
                  "barriers=%llu wait=%llu entry=%llu issue=%llu work=%llu join=%llu "
                  "tail=%llu idle=%llu groups=%llu single=%llu rows=%llu cuts=%llu "
                  "pack=%llu batches=%llu layers=%llu nodes=%u\n",v->width,
           (unsigned long long)wall,
           (unsigned long long)v->sum[1],(unsigned long long)v->sum[2],
           (unsigned long long)v->sum[3],(unsigned long long)v->sum[4],
           (unsigned long long)v->sum[5],(unsigned long long)v->sum[6],
           (unsigned long long)v->sum[7],(unsigned long long)v->sum[8],
           (unsigned long long)v->sum[9],(unsigned long long)v->sum[0],
           (unsigned long long)v->visits,(unsigned long long)v->waits,
           (unsigned long long)v->route_entry,(unsigned long long)v->route_issue,
           (unsigned long long)v->route_work,(unsigned long long)v->route_join,
           (unsigned long long)v->route_barrier,(unsigned long long)v->route_idle,
           (unsigned long long)v->groups,(unsigned long long)v->single,
           (unsigned long long)v->rows,(unsigned long long)v->flags,
           (unsigned long long)v->prepack,(unsigned long long)v->batches,
           (unsigned long long)v->count[1],v->walked);
    v->active=0;
}
