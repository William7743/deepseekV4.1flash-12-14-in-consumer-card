// Device allocation shared between expert triplets and the active KV mirror.
// The GGML host cache remains authoritative for edits, rollback, and snapshots.
namespace {
constexpr int kv_limit=8704, kv_time=3, kv_heads=64, kv_dim=512;
constexpr int kv_page_rows=64, kv_row_bytes=1024, kv_slot_rows=bytes*3/kv_row_bytes;
static_assert(bytes*3==kv_slot_rows*kv_row_bytes);
constexpr int kv_pages_per_plane=(kv_limit+kv_page_rows-1)/kv_page_rows;
struct KPage {
    uint64_t present=0;
    int device=0;
    alignas(64) uint16_t rows[kv_page_rows][kv_dim];
    explicit KPage(int offset): device(offset){}
};
struct KVPool {
    std::unique_ptr<KPage> pages[L][kv_time][kv_pages_per_plane];
    static constexpr int nr=kv_limit*kv_time;
    static constexpr size_t qbytes=kv_time*kv_heads*kv_dim*sizeof(float);
    static constexpr int maxpush=512;
    int npage=0,limit=0,alloc=0,maxalloc=0;
    int mode=0,epochs=0;
    uint64_t work=0,drops=0,returned=0,hit=0,miss=0,dedup=0,queries=0,offs=0,refused=0;
    size_t occupied=0;
    int *host_offsets=nullptr, *dev_offsets=nullptr;
    int *host_patch=nullptr,*dev_patch=nullptr;
    uint16_t *host_rows=nullptr,*dev_rows=nullptr;
    float *host_scores=nullptr,*dev_scores=nullptr;
    float *host_q=nullptr,*dev_raw=nullptr;

    std::vector<int> index;
    int pitch=0,push=0,last_m=0,peak=0;
    s4_kv_view view{};
    void init(){
        if(host_offsets) return;
        limit=cache.capacity;
        if(!limit||!cache.active||cache.planned||cache.shadow) return;
        auto paired=[](auto **h,auto **d,size_t n){
           CK(musaHostAlloc((void**)h,n,musaHostAllocDefault));
           CK(musaMalloc((void**)d,n));
        };
        paired(&host_offsets,&dev_offsets,nr*sizeof(int));
        paired(&host_patch,&dev_patch,maxpush*sizeof(int));
        paired(&host_rows,&dev_rows,maxpush*kv_row_bytes);
        paired(&host_scores,&dev_scores,size_t(nr)*64*sizeof(float));
        paired(&host_q,&dev_raw,qbytes);

        index.resize(nr);
        fprintf(stderr,"KV pool ready; expert slots=%d extra_slots=%d page=%d rows\n",limit,cache.kv_extra,kv_page_rows);
    }
    void report(const char *tag) const {
        if(!host_offsets)return;
        fprintf(stderr,"KVPOOL %s epoch=%d mode=%d calls=%lu heads=%lu pages=%d unique_rows=%zu high=%d cap=%d live=%d off=%d peak=%d evict=%lu return=%lu hit=%lu upload=%lu share=%lu refused=%lu\n",
               tag,epochs,mode,work,queries,npage,occupied,peak,cache.capacity,cache.live,alloc,maxalloc,drops,returned,hit,miss,dedup,refused);
    }
    void release_pages() {
        if(npage){
            CK(musaStreamSynchronize(cache.st));
            for(auto &layer:pages)for(auto &plane:layer)for(auto &p:plane)p.reset();
        }
        returned+=limit-cache.capacity;
        if(limit)cache.capacity=limit;
        npage=0;occupied=0;alloc=0;
    }
    void finish(){
        if(!host_offsets)return;
        report("end");release_pages();
        for(void* p:std::initializer_list<void*>{host_offsets,host_patch,host_rows,host_scores,host_q})CK(musaFreeHost(p));
        for(void* p:std::initializer_list<void*>{dev_offsets,dev_patch,dev_rows,dev_scores,dev_raw})CK(musaFree(p));
        host_offsets=nullptr;
    }
    void begin(int next, int id) {
        if(next==mode&&id==epochs)return;
        report("switch");
        if(next!=mode || !next || id<epochs)release_pages();
        mode=next;epochs=id;
        work=queries=drops=returned=hit=miss=dedup=refused=0;
        maxalloc=alloc;peak=0;last_m=0;
        fprintf(stderr,"KVBEGIN epoch=%d mode=%d expert_max=%d active=%d\n",id,mode,cache.capacity,cache.live);
    }
    // Page addresses descend from the high end. Expert addresses stay fixed.
    // All transfers and kernels touching the pool run in cache.st order.
    bool room(int count){
        if(!count)return true;
        const int needed=((npage+count)*kv_page_rows+kv_slot_rows-1)/kv_slot_rows;
        const int spare=mode==2 ? cache.kv_extra : 0;
        if(needed>std::min(192,limit/2) || (mode==2&&needed>spare)){
            refused++;return false;
        }
        const int cap=limit-std::max(0,needed-spare);
        if(cap < cache.capacity){
            if(cache.pages.count)std::abort();
            if(cache.live>cap){
                for(auto &layer:cache.slots)for(auto &r:layer)if(r.slot>=cap){r=Record{};drops++;}
                cache.live=cap;
            }
            cache.capacity=cap;
        }
        alloc=needed;maxalloc=std::max(maxalloc,needed);
        return true;
    }
    int next_page(){
        return (limit+(mode==2 ? cache.kv_extra : 0))*kv_slot_rows-(++npage)*kv_page_rows;
    }
};
KVPool pool;
}
__global__ void s4_scatter_rows(uint32_t *bank, const uint32_t *rows,const int *targets){
    const int j=blockIdx.x;
    bank[size_t(targets[j])*256+threadIdx.x]=rows[j*256+threadIdx.x];
}
static void upload_rows(){
    if(!pool.push)return;
    const int n=pool.push;
    CK(musaMemcpyAsync(pool.dev_patch,pool.host_patch,n*4,musaMemcpyHostToDevice,cache.st));
    CK(musaMemcpyAsync(pool.dev_rows,pool.host_rows,size_t(n)*kv_row_bytes,musaMemcpyHostToDevice,cache.st));
    s4_scatter_rows<<<n,256,0,cache.st>>>((uint32_t*)cache.weights,(uint32_t*)pool.dev_rows,pool.dev_patch);
    CK(musaGetLastError());
    pool.push=0;
}
extern "C" const s4_kv_view *s4_kv_scores(int layer, int t, int n, const float *q, const uint16_t *k, int kstride, const uint16_t *mask, int mstride) {
    if (t<1||t>kv_time||n<1||n>kv_limit||layer<0||layer>=L||!mask||!q||!k)return nullptr;
    std::lock_guard<std::mutex> hold(cache.mutex);
    cache.init();
    if(!cache.active||!cache.st||cache.planned||cache.shadow)return nullptr;
    pool.init();
    if(!pool.host_offsets)return nullptr;
    if(layer==0){
        int m=option("S4_KV_MODE",0),epoch=1;
        if(auto ctl=getenv("S4_KV_CONTROL")){
            FILE *fp=fopen(ctl,"r");
            if(!fp)std::abort();
            int cnt=fscanf(fp,"%d %d",&m,&epoch);fclose(fp);
            if(cnt!=2||m<0||m>3)std::abort();
        }
        pool.begin(m,epoch);
    }
    if(!pool.mode)return nullptr;
    int high=0,newpages=0, counts[kv_time]={};
    bool missing[kv_time][kv_pages_per_plane]={};
    static constexpr int K=kv_dim;
    auto row=[&](int j,int i){return k+size_t(j)*kstride+i*K;};
    for(int j=0;j<t;j++){
        int count=0;
        for(int i=0;i<n;i++){
            if(mask[j*mstride+i]==0xfc00)continue;
            int variant=j;
            for(int prev=0;prev<j;++prev){
                if(mask[prev*mstride+i]!=0xfc00 && (kstride==0 || !memcmp(row(prev,i),row(j,i),kv_row_bytes))){
                    variant=prev;pool.dedup++;break;
                }
            }
            int page=i/kv_page_rows;
            if(!pool.pages[layer][variant][page]&&!missing[variant][page]){
                missing[variant][page]=true;newpages++;
            }
            pool.index[j*n+i]=count;
            pool.host_offsets[j*kv_limit+count++]=variant*kv_limit+i;
        }
        high=std::max(high,count);
        counts[j]=count;
    }
    if(!high||!pool.room(newpages))return nullptr;
    const int pitch=(high+3)/4*4;
    pool.peak=std::max(pool.peak,high);
    pool.pitch=pitch;
    // Compact the indices in place. Source segments start at j * kv_limit.
    for(int j=0;j<t;j++){
        const int count=counts[j];
        for(int i=0;i<count;i++){
            const int code=pool.host_offsets[j*kv_limit+i], variant=code/kv_limit, pos=code%kv_limit;
            const uint16_t *w=row(variant,pos);
            const int p=pos/kv_page_rows,off=pos%kv_page_rows;
            auto &page=pool.pages[layer][variant][p];
            if(!page)page.reset(new KPage(pool.next_page()));
            const int physical=page->device+off;
            const uint64_t bit=UINT64_C(1)<<off;
            if(!(page->present&bit)||memcmp(page->rows[off],w,kv_row_bytes)){
                if(!(page->present&bit))pool.occupied++;
                page->present|=bit;
                memcpy(page->rows[off],w,kv_row_bytes);
                memcpy(pool.host_rows+pool.push*K,w,kv_row_bytes);
                pool.host_patch[pool.push++]=physical;
                pool.miss++;
                if(pool.push==KVPool::maxpush){
                    upload_rows();
                    CK(musaStreamSynchronize(cache.st));
                }
            } else pool.hit++;
            pool.host_offsets[j*pitch+i]=physical;
        }
        std::fill(pool.host_offsets+j*pitch+count,pool.host_offsets+(j+1)*pitch,-1);
    }
    upload_rows();
    const int nq=t*kv_heads*K;
    memcpy(pool.host_q,q,nq*sizeof(float));
    auto st=cache.st;
    CK(musaMemcpyAsync(pool.dev_raw,pool.host_q,nq*4,musaMemcpyHostToDevice,st));
    CK(musaMemcpyAsync(pool.dev_offsets,pool.host_offsets,t*pitch*4,musaMemcpyHostToDevice,st));

    qk_group<4,128><<<dim3(pitch/4,kv_heads*t/4),128,0,st>>>(
            (const half*)cache.weights,pool.dev_raw,pool.dev_offsets,pool.dev_scores,kv_heads,pitch);
    CK(musaGetLastError());
    CK(musaMemcpyAsync(pool.host_scores,pool.dev_scores,size_t(kv_heads)*t*pitch*4,musaMemcpyDeviceToHost,st));
    CK(musaStreamSynchronize(st));
    pool.work++;
    pool.queries+=t*kv_heads;
    pool.view={pool.host_scores,pool.index.data(),pitch,n,pool.mode==3};
    if(layer==39&&(pool.work<125||pool.work%200==0))pool.report("sample");
    return &pool.view;
}
