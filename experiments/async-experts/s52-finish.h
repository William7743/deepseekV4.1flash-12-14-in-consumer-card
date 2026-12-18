// Harvest in batches only after ready work is exhausted. One caller may
// block briefly. Everyone else can run independent tiles and GPU staging.
static void s52_collect(const struct ggml_compute_params *p,const struct ggml_tensor *glu) {
    if(!s52.enabled || atomic_load_explicit(&s52.active,memory_order_acquire)==0 ||
        atomic_load_explicit(&s52.lock,memory_order_relaxed))return;
    int zero=0;
    if(!atomic_compare_exchange_strong_explicit(&s52.lock,&zero,1,memory_order_acquire,memory_order_relaxed))return;
    if(atomic_load_explicit(&s52.active,memory_order_acquire)>0){
        struct io_event events[32];
        struct timespec wait={0,100000};
        const long z=syscall(SYS_io_getevents,s52.ctx,1,32,events,&wait);
        if(z<0 && errno!=EINTR)GGML_ABORT("S52 completion queue failed");
        if(z==0)++s52.waits;
        if(z>0)++s52.harvested;
        for(long h=0;h<z;++h) {
            struct io_event ev=events[h];
            int a=(int)ev.data-1;
            GGML_ASSERT(a>=0 && a<s35.count*3);
            struct s52_read *op=&s52.entries[a];
            while(atomic_load_explicit(&op->ready,memory_order_acquire)!=e20io.epoch)_mm_pause();
            const int g=a/3,k=a%3,e=s35.groups[g].expert;
            const int key=op->key,loc=op->loc;
            GGML_ASSERT(key==3*(e20io.layer*384+e)+k && ev.obj==(uintptr_t)&op->cb);
            const bool ok=ev.res2==0 && ev.res==(int64_t)op->cb.aio_nbytes;
            const unsigned char *ptr=ok?op->direct:op->raw;
            const long long took=e25_us()-op->begin;
            if(ok && s52.verify && s52.compared<24){
                ssize_t m;
                do{m=pread(op->cb.aio_fildes,s52.reference,op->cb.aio_nbytes,op->cb.aio_offset);}
                while(m<0 && errno==EINTR);
                if(m!=(ssize_t)op->cb.aio_nbytes ||
                    memcmp(s52.reference,(void *)(uintptr_t)op->cb.aio_buf,(size_t)m))
                    GGML_ABORT("S52 aligned read mismatch");
                ++s52.compared;
            }
            pthread_mutex_lock(&e20_io_lock);
            GGML_ASSERT(e20io.slot[loc].key==key && e20io.slot[loc].epoch==e20io.epoch);
            if(ok) {
                e20io.owner[key]=loc+1;++e20io.reads;
                struct e25_entry *r=&e25.item[key];
                ++e25.gen;e25.cross+=(r->pre>0 && r->reads>0);
                e25.us+=took;e25.reread+=r->reads>0;
                if (r->reads<65535)++r->reads;
                r->cost=(unsigned char)(took>=2000?4:took>=1000?2:1);
                s51_touch(key,r);
            } else {
                ++s52.errors;++e20io.errors;
                e20io.slot[loc].time=0;
            }
            pthread_mutex_unlock(&e20_io_lock);
            ++s52.done;
            atomic_fetch_sub_explicit(&s52.active,1,memory_order_acq_rel);
            e20io.pointer[k][e]=ptr;
            if(k==2)s35_mark(p,glu,g);else s35_post(g,k);
        }
    }
    atomic_store_explicit(&s52.lock,0,memory_order_release);
}
