#pragma once
// Included in rows.mu. Issue only from the routed leader after both shared
// inputs have been consumed. Scratch is returned before the next graph node.
static bool c70_dense_active=false;
static int c70_dense_width=0;
static unsigned long long c70_issues=0, c70_joined=0;
extern "C" __attribute__((visibility("default")))
void s70_dense_start(const void *raw, const void *acts, int t) {
    if (c70_dense_active || t<4 || t>6) std::abort();
    std::unique_lock<std::mutex> owner(dense_mutex);
    auto *w=get_full(raw,72,5120,1);
    work.init();
    const auto *bytes=static_cast<const uint8_t *>(acts);
    const int n=t*72;
    for (int i=0;i<n;++i) {
        memcpy(work.hx+32*i,bytes+34*i+2,32);
        memcpy(work.hx+32*n+2*i,bytes+34*i,2);
    }
    work.submit(w,nullptr,t,[&](){
        const int words=n*34/4;
        s4mm::mm_stage<<<(words+127)/128,128,0,work.st>>>(
            (const uint32_t *)work.mxh,(uint32_t *)work.gx,words);
        if (std::getenv("S70_Q8_DOWN")) {
            const int npad=s4mm::pad(5120);
            const int *p=static_cast<const int *>(w->device_weights);
            const half *scale=(const half *)(p+size_t(npad)*72*8);
            s4mm::s26_ordered<72,2,4,0><<<320,64,0,work.st>>>(p,scale,
                (const s4mm::A8 *)work.gx,(const half *)(work.gx+32*n),work.gy,5120,t,npad,0);
        } else s4mm::run<16,72,8>(work,w,t,work.gy);
    });
    CK(musaGetLastError());
    c70_dense_active=true;
    c70_dense_width=t;
    ++c70_issues;
    owner.release();
}
extern "C" __attribute__((visibility("default")))
void s70_dense_join(float *dst, int t) {
    if(!c70_dense_active || c70_dense_width!=t) std::abort();
    std::unique_lock<std::mutex> lock(dense_mutex,std::adopt_lock);
    CK(musaStreamSynchronize(work.st));
    memcpy(dst,work.hy,size_t(5120)*t*sizeof(float));
    c70_dense_active=false;
    ++c70_joined;
    if(c70_joined==1 || c70_joined%250==0)
        std::fprintf(stderr,"C71 issued=%llu joined=%llu width=%d\n",c70_issues,c70_joined,t);
}
