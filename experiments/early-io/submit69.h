// Optional second experiment. Graph leader prepares the same list, helper
// threads submit it while independent graph nodes execute. No extra data pool.
#pragma once
#include <pthread.h>
#include <stdatomic.h>

enum { s69_helpers=6 };
static struct {
    pthread_t tid[s69_helpers];
    pthread_mutex_t mutex;
    pthread_cond_t launch, finished;
    unsigned long long sequence;
    int live, done, running, stop, tried;
    _Atomic int next;
    unsigned long long jobs, wait_us;
} s69={.mutex=PTHREAD_MUTEX_INITIALIZER,.launch=PTHREAD_COND_INITIALIZER,
       .finished=PTHREAD_COND_INITIALIZER};

static void *s69_worker(void *unused) {
    (void)unused;
    unsigned long long seen=0;
    pthread_mutex_lock(&s69.mutex);
    for (;;) {
        while (s69.sequence==seen && !s69.stop) pthread_cond_wait(&s69.launch,&s69.mutex);
        if (s69.stop) break;
        seen=s69.sequence;
        pthread_mutex_unlock(&s69.mutex);
        for (;;) {
            const int a=atomic_fetch_add_explicit(&s69.next,1,memory_order_relaxed);
            if (a>=3*e68.n) break;
            s52_tag=e68_count+a;
            e68.result[a]=e20_get(e68.groups[a/3],a%3);
            s52_tag=-1;
        }
        pthread_mutex_lock(&s69.mutex);
        if (++s69.done==s69.live) pthread_cond_signal(&s69.finished);
    }
    pthread_mutex_unlock(&s69.mutex);
    return NULL;
}

static void s69_join(void) {
    if (!s69.running) return;
    const long long start=e25_us();
    pthread_mutex_lock(&s69.mutex);
    while (s69.done < s69.live) pthread_cond_wait(&s69.finished,&s69.mutex);
    pthread_mutex_unlock(&s69.mutex);
    s69.running=0;
    s69.wait_us+=e25_us()-start;
}

static void s69_start(void) {
    if (!s69.tried) {
        s69.tried=1;
        for(int i=0;i<s69_helpers;++i) {
            if (pthread_create(s69.tid+i,NULL,s69_worker,NULL)!=0) break;
            ++s69.live;
        }
    }
    if (!s69.live) {
        // No work has been issued, so return to ordinary placement and reads.
        e68.gate=NULL;
        return;
    }
    pthread_mutex_lock(&s69.mutex);
    GGML_ASSERT(!s69.running);
    s69.running=1;
    s69.done=0;
    ++s69.jobs;
    atomic_store_explicit(&s69.next,0,memory_order_relaxed);
    ++s69.sequence;
    pthread_cond_broadcast(&s69.launch);
    pthread_mutex_unlock(&s69.mutex);
}

static void s69_shutdown(void) {
    if (!s69.tried) return;
    s69_join();
    pthread_mutex_lock(&s69.mutex);
    s69.stop=1;
    pthread_cond_broadcast(&s69.launch);
    pthread_mutex_unlock(&s69.mutex);
    for (int i=0;i<s69.live;++i) pthread_join(s69.tid[i],NULL);
    fprintf(stderr,"E69 helpers=%d jobs=%llu wait_us=%llu\n",s69.live,s69.jobs,s69.wait_us);
    s69.sequence=s69.jobs=s69.wait_us=0;
    s69.done=s69.live=s69.stop=s69.tried=0;
}
__attribute__((destructor)) static void s69_release(void) { s69_shutdown(); }
