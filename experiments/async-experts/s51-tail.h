#pragma once
// A request-local retention policy for immutable weight projections. The
// previous direct ring and all of its epoch exclusions remain authoritative.
// No prompt, token ids or activations are retained.
static struct {
    int enabled,maximum,reported,active;
    uint16_t age[E25_KEYS];
    uint64_t bonus[E25_KEYS];
} s51;
static inline int s51_configure(int cap){
    s51.enabled=getenv("E51_TAIL") && atoi(getenv("E51_TAIL"))==1;
    const char *pool=getenv("E51_POOL");
    int limit=pool?atoi(pool):cap;
    if(limit<cap || limit>1920)limit=cap;
    s51.maximum=limit;
    return limit;
}
static uint64_t s51_quantity(const char *path) {
    FILE *f=fopen(path,"r");
    unsigned long long v=0;
    int ok=f?fscanf(f,"%llu",&v):0;
    if(f)fclose(f);
    return ok==1?v:0;
}
static void s51_reserve(void) {
    s51.active=s51.enabled && e20io.have_long && e20io.is_short && e20io.is_short();
    const int floor=e20io.reserved;
    if (s51.maximum<=floor || e20io.stamp || e20io.requests || !e20io.have_long ||
        e20io.cap<384 || !e20io.is_short || !e20io.is_short())return;
    const uint64_t high=s51_quantity("/sys/fs/cgroup/memory.high");
    const uint64_t hard=s51_quantity("/sys/fs/cgroup/memory.max");
    const uint64_t now=s51_quantity("/sys/fs/cgroup/memory.current");
    const uint64_t bound=hard && high ? (hard<high?hard:high):0;
    // Leave one GiB for transient untracked allocations. If little room
    // remains, keep the established floor and never shrink active slots.
    const uint64_t margin=UINT64_C(1024)*1024*1024;
    int selected=floor;
    if(now && bound>margin && now<bound-margin){
        uint64_t fit=(bound-margin-now)/E20_UNIT;
        if(fit>(unsigned)floor)selected=(int)(fit>(unsigned)s51.maximum?s51.maximum:fit);
    }
    e20io.cap=selected;
    if(!s51.reported){
        fprintf(stderr,"S51 frames=%d base=%d max=%d headroom_mib=%llu\n",
            selected,floor,s51.maximum,(unsigned long long)(bound>now?(bound-now)/1048576:0));
        s51.reported=1;
    }
}
static inline void s51_touch(int key,const struct e25_entry *r) {
    if(!s51.active)return;
    const unsigned age=s51.age[key];
    // A bounded bonus in projection touches. A very recent prefill hit
    // survives longer than a single early occurrence. Hits and rereads
    // contribute only inside the current request.
    const unsigned score=40*(age>0 && age<=16)+60*(r->pre>=2)+45*(age>0 && age<=4)
                        +30*(r->hits>0)+24*(r->reads>=2);
    s51.bonus[key]=(uint64_t)e20io.cap*score/100;
}
