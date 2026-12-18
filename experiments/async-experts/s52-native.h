#pragma once
// The native Linux AIO queue owns a reserved ring frame until its completion.
// One descriptor per distinct (expert,projection). No native NVMe controller
// ownership, no speculative reads and no changes to router or attention.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <stdatomic.h>
enum { s52_limit=108 };
struct s52_read {
    _Alignas(64) struct iocb cb;
    atomic_uint ready;
    int key,loc;
    const unsigned char *raw,*direct;
    long long begin;
};
static struct {
    struct s52_read entries[s52_limit];
    _Alignas(64) atomic_int active;
    _Alignas(64) atomic_int lock;
    atomic_ullong posted,refused;
    uint64_t done,errors,compared,harvested,waits;
    aio_context_t ctx;
    int enabled,verify;
    unsigned char *reference;
} s52;
static _Thread_local int s52_tag=-1;
static void s52_boot(void) {
    const char *setting=getenv("E52_AIO");
    if (!setting || atoi(setting)!=1)return;
    s52.verify=getenv("E52_CHECK")!=NULL;
    if(s52.verify && posix_memalign((void**)&s52.reference,4096,E20_UNIT))return;
    if(syscall(SYS_io_setup,128,&s52.ctx)!=0) {
        free(s52.reference);s52.reference=NULL;
        fprintf(stderr,"S52 setup_failed=%d\n",errno);return;
    }
    s52.enabled=1;
}
static void s52_status(void) {
    if(!s52.enabled || !s52.done)return;
    GGML_ASSERT(!atomic_load(&s52.active));
    fprintf(stderr,"S52 posted=%llu done=%llu errors=%llu refused=%llu compared=%llu batches=%llu waits=%llu\n",
        (unsigned long long)atomic_load(&s52.posted),(unsigned long long)s52.done,
        (unsigned long long)s52.errors,(unsigned long long)atomic_load(&s52.refused),
        (unsigned long long)s52.compared,(unsigned long long)s52.harvested,(unsigned long long)s52.waits);
}
static bool s52_issue(int fd,off_t file_pos,int key,int loc,const unsigned char *raw,size_t n) {
    if(s52_tag<0 || !s52.enabled || !e20io.direct)return false;
    GGML_ASSERT(s52_tag<s52_limit && n<=946 && n>0);
    struct s52_read *item=s52.entries+s52_tag;
    unsigned char *dst=e20io.arena+(size_t)loc*E20_UNIT;
    struct iocb *cb=&item->cb;
    memset(cb,0,sizeof(*cb));
    cb->aio_data=s52_tag+1;
    cb->aio_lio_opcode=IOCB_CMD_PREAD;
    cb->aio_fildes=fd;cb->aio_buf=(uintptr_t)dst;
    cb->aio_nbytes=n*4096;cb->aio_offset=file_pos&~(off_t)4095;
    item->key=key;item->loc=loc;item->raw=raw;
    item->direct=dst+(file_pos&4095);
    item->begin=e25_us();
    atomic_store_explicit(&item->ready,e20io.epoch,memory_order_release);
    // Announce before submission. Workers can only harvest an event placed
    // on the kernel completion queue. A short/failed submit never yields one.
    atomic_fetch_add_explicit(&s52.active,1,memory_order_acq_rel);
    long rc;
    do{rc=syscall(SYS_io_submit,s52.ctx,1,&cb);}while(rc==-1 && errno==EINTR);
    if(rc==1){atomic_fetch_add(&s52.posted,1);return true;}
    atomic_fetch_sub_explicit(&s52.active,1,memory_order_acq_rel);
    atomic_fetch_add(&s52.refused,1);
    return false;
}
