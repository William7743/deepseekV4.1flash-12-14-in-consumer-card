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
// Compact the shared F16 K/V rows by exact contents. The key only routes
// lookups. An entry is reusable only after comparing all 1,024 bytes.
struct KeyLink {
    uint64_t key;
    int row;
    int next;
    const uint16_t *source;
};
static uint64_t fingerprint(const uint16_t *s) {
    uint64_t a,b,c;
    memcpy(&a,s,8);
    memcpy(&b,s+244,8);
    memcpy(&c,s+464,8);
    a=(a^(b*0x9e3779b185ebca87ULL)^c)*0xd6e8feb86659fd93ULL;
    return a^(a>>31);
}
struct ContentSet {
    std::vector<KeyLink> items;
    std::vector<int> heads;
    int npage=0;
    // Only previous items can point into persistent, exactly compared host shadows.
    int find(uint64_t key,const uint16_t *s) const {
        if(heads.empty())return -1;
        for(int p=heads[key&(heads.size()-1)];p>=0;p=items[p].next) {
            const auto &e=items[p];
            if(e.key==key&&!memcmp(s,e.source,kv_row_bytes))return p;
        }
        return -1;
    }
    int insert(const uint16_t *s,uint64_t key,int row){
        int &start=heads[key&(heads.size()-1)];
        items.push_back({key,row,start,s});
        return start=int(items.size())-1;
    }
    void reset(int n){
        int cap=64;
        while(cap<2*n)cap*=2;
        heads.assign(cap,-1);items.clear();
    }
};
struct KVPool {
    ContentSet content[L],temporary;
    std::vector<unsigned char> row_used;
    std::array<int,kv_limit*kv_time> physical;
    int head_count=64;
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
        for(auto &layout:content){layout.reset(0);layout.npage=0;}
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
        fprintf(stderr,"KVBEGIN epoch=%d mode=%d expert_max=%d active=%d q_heads=%d\n",id,mode,cache.capacity,cache.live,head_count);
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
extern "C" const s4_kv_view *s4_kv_scores(int layer, int t, int n, const float *q, const uint16_t *k, int kstride, const uint16_t *mask, int mstride,int which,int epoch,int heads) {
    if (t<1||t>kv_time||n<1||n>kv_limit||layer<0||layer>=L||!mask||!q||!k)return nullptr;
    std::lock_guard<std::mutex> hold(cache.mutex);
    cache.init();
    if(!cache.active||!cache.st||cache.planned||cache.shadow)return nullptr;
    pool.init();
    if(!pool.host_offsets)return nullptr;
    if(layer==0){
        pool.head_count=heads;
        pool.begin(which,epoch);
    }
    if(!pool.mode||!heads||pool.mode!=which||heads<4||heads>64||heads%4)return nullptr;
    const int K=kv_dim;
    auto &old=pool.content[layer];
    auto &fresh=pool.temporary;
    fresh.reset(t*n);
    auto &used=pool.row_used;
    used.assign(old.npage*kv_page_rows,0);
    int counts[kv_time]={},high=0;
    for(int u=0;u<t;++u){
        int count=0;
        for(int i=0;i<n;++i){
            if(mask[u*mstride+i]==0xfc00)continue;
            auto row=k+size_t(u)*kstride+i*K;
            auto code=fingerprint(row);
            int id=fresh.find(code,row);
            if(id>=0)pool.dedup++;
            else {
                int prev=old.find(code,row), slot=-1;
                if(prev>=0){slot=old.items[prev].row;used[slot]=1;pool.hit++;}
                id=fresh.insert(row,code,slot);
            }
            pool.index[u*n+i]=count;
            pool.host_offsets[u*kv_limit+count++]=id;
        }
        high=std::max(high,count);counts[u]=count;
    }
    const int needed=(int(fresh.items.size())+kv_page_rows-1)/kv_page_rows;
    const int delta=std::max(0,needed-old.npage);
    if(!high||!pool.room(delta))return nullptr;
    for(int i=old.npage;i<needed;i++){
        auto &p=pool.pages[layer][i/kv_pages_per_plane][i%kv_pages_per_plane];
        p.reset(new KPage(pool.next_page()));
    }
    fresh.npage=std::max(old.npage,needed);
    used.resize(fresh.npage*kv_page_rows,0);
    int cursor=0;
    for(auto &e:fresh.items) {
        const bool needs_upload=e.row<0;
        if(needs_upload){
            while(cursor<int(used.size())&&used[cursor])cursor++;
            if(cursor>=int(used.size()))std::abort();
            e.row=cursor++;
        }
        const int page_id=e.row/kv_page_rows,offset=e.row%kv_page_rows;
        KPage &pg=*pool.pages[layer][page_id/kv_pages_per_plane][page_id%kv_pages_per_plane];
        const int physical=pg.device+offset;
        if(needs_upload){
            memcpy(pg.rows[offset],e.source,kv_row_bytes);
            memcpy(pool.host_rows+pool.push*K,e.source,kv_row_bytes);
            pool.host_patch[pool.push++]=physical;
            pool.miss++;
            if(pool.push==KVPool::maxpush){upload_rows();CK(musaStreamSynchronize(cache.st));}
        }
        e.source=pg.rows[offset];
        pool.physical[&e-fresh.items.data()]=physical;
    }
    pool.occupied=pool.occupied-old.items.size()+fresh.items.size();
    const int pitch=(high+3)/4*4;
    pool.peak=std::max(pool.peak,high);
    pool.pitch=pitch;
    for(int j=0;j<t;j++){
       for(int i=0;i<counts[j];i++)pool.host_offsets[j*pitch+i]=pool.physical[pool.host_offsets[j*kv_limit+i]];
       std::fill(pool.host_offsets+j*pitch+counts[j],pool.host_offsets+(j+1)*pitch,-1);
    }
    std::swap(old,fresh);

    upload_rows();
    const int nq=t*heads*K;
    for(int j=0;j<t;j++)memcpy(pool.host_q+j*heads*K,q+j*64*K,heads*K*sizeof(float));
    auto st=cache.st;
    CK(musaMemcpyAsync(pool.dev_raw,pool.host_q,nq*4,musaMemcpyHostToDevice,st));
    CK(musaMemcpyAsync(pool.dev_offsets,pool.host_offsets,t*pitch*4,musaMemcpyHostToDevice,st));

    qk_group<4,128><<<dim3(pitch/4,heads*t/4),128,0,st>>>(
            (const half*)cache.weights,pool.dev_raw,pool.dev_offsets,pool.dev_scores,heads,pitch);
    CK(musaGetLastError());
    CK(musaMemcpyAsync(pool.host_scores,pool.dev_scores,size_t(heads)*t*pitch*4,musaMemcpyDeviceToHost,st));
    CK(musaStreamSynchronize(st));
    pool.work++;
    pool.queries+=t*heads;
    pool.view={pool.host_scores,pool.index.data(),pitch,n,pool.mode==3,heads};
    if(layer==39&&(pool.work<125||pool.work%200==0))pool.report("sample");
    return &pool.view;
}
