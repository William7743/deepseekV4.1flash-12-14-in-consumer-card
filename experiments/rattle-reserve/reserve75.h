#pragma once
// One active graph, one immutable model. This thread only asks Linux to
// back anonymous addresses. It never fills a weight or publishes a cache hit.
#include <stdatomic.h>
#include <pthread.h>
#include <sys/mman.h>
#include <stdint.h>
#include <errno.h>

#define S75_LIMIT 6144
#define S75_BASE 1536
#define S75_MARGIN (UINT64_C(12) << 30)
struct s75_context {
    unsigned char *ptr;
    int cap, ahead, next, started, prepared, error, enabled;
    unsigned scans;
    long long begin, elapsed;
    pthread_t worker;
    atomic_int stop;
};
static struct s75_context s75;

static inline int s75_capacity(int floor,int maximum,uint64_t high,uint64_t hard,uint64_t current) {
    if (!high || !hard || !current || maximum>S75_LIMIT || floor<1 || maximum<floor) return floor;
    const uint64_t bound=high<hard ? high : hard;
    if (current>=bound || bound-current<=S75_MARGIN) return floor;
    const uint64_t frames=(bound-current-S75_MARGIN)/E20_UNIT;
    return frames<=(unsigned)floor ? floor : frames>=(unsigned)maximum ? maximum : (int)frames;
}

static void * s75_prepare(void *arg) {
    struct s75_context *s=arg;
#ifdef MADV_POPULATE_WRITE
    // Groups of two projections keep the mapping lock's hold time bounded.
    for(int k=S75_BASE;k<s->ahead && !atomic_load_explicit(&s->stop,memory_order_relaxed);) {
        int step=s->ahead-k>2 ? 2 : s->ahead-k;
        if(madvise(s->ptr+(size_t)k*E20_UNIT,(size_t)step*E20_UNIT,MADV_POPULATE_WRITE)!=0) {
            s->error=errno;
            break;
        }
        s->prepared+=step;
        k+=step;
    }
#else
    s->error=ENOSYS;
#endif
    s->elapsed=e25_us()-s->begin;
    return NULL;
}

// Called by the graph owner before any access to this allocation.
static void s75_open(unsigned char *ptr,int cap,int warm) {
    if(s75.enabled || !ptr || cap<=S75_BASE || cap>S75_LIMIT) return;
    s75.ptr=ptr;
    s75.cap=cap;
    s75.next=0;
    s75.enabled=1;
    s75.scans=0;
    s75.started=s75.error=s75.prepared=0;
    s75.elapsed=0;
    s75.ahead=warm ? (cap<4096 ? cap : 4096) : 0;
    atomic_store_explicit(&s75.stop,0,memory_order_relaxed);
    if(s75.ahead) {
        s75.begin=e25_us();
        s75.error=pthread_create(&s75.worker,NULL,s75_prepare,&s75);
        s75.started=s75.error==0;
    }
}

// Under the original e20_io_lock. Each untouched slot is handed out at most
// once, including when a read fails. The old epoch-aware replacement still
// handles a full cache and can recover a failed slot in a later epoch.
static inline int s75_unused(int cap) {
    if(!s75.enabled || cap!=s75.cap)return -1;
    if(s75.next<cap)return s75.next++;
    ++s75.scans;
    return -1;
}

static void s75_close(void) {
    if(!s75.enabled)return;
    atomic_store_explicit(&s75.stop,1,memory_order_relaxed);
    if(s75.started && pthread_join(s75.worker,NULL))abort();
    s75.started=0;
    s75.enabled=0;
}
