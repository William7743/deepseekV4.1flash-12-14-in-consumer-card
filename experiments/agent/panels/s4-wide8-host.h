#pragma once
// This client of the CPU_Mapped fast path is entered only with one team
// holding s4h8_mutex. Each device row prefix has a disjoint host suffix.
typedef int (*s4_w8_fn)(int, const void *, const void *, float *, int, int, int, int, int, int);
static s4_w8_fn s4_w8_bind(void) {
    static int attempted=0;
    static s4_w8_fn fn=NULL;
    if (!attempted) {
        attempted=1;
        const char *path=getenv("S4_HYBRID_LIB");
        if (!path || path[0]!='/' || !s4_hybrid())return NULL;
        void *lib=dlopen(path,RTLD_LOCAL|RTLD_NOW|RTLD_NOLOAD);
        if (!lib)return NULL;
        void *entry=dlsym(lib,"s4_wide8");
        _Static_assert(sizeof(fn)==sizeof(entry), "function pointer");
        memcpy(&fn,&entry,sizeof(fn));
        dlclose(lib); // s4_bind_hybrid retains this library for the process
    }
    return fn;
}
static struct {
   int gpu,keep,mode;
   s4_w8_fn fn;
   atomic_int success;
   uint64_t calls,elements,deferred;
} s4_w8;
static void s4_w8_config(const char *name,int nb,int nr,int t,int ng,int workers) {
    s4_w8.gpu=0;
    if (workers<4 || t<64 || !getenv("S4_W8"))return;
    const int minimum=getenv("S4_W8_MIN")?atoi(getenv("S4_W8_MIN")):256;
    if(t<minimum || minimum<64 || minimum>2048)return;
    const char *value=NULL;
    int keep=nr;
    if(nb==40 && nr==32768 && ng==1 && strstr(name,"attn_q_b.")) {
        if(!getenv("S4_ROWS_Q"))return;
        int pct=atoi(getenv("S4_ROWS_Q"));
        if(pct<1 || pct>100)return;
        keep=((nr/16*pct+50)/100)*16;
        value=getenv("S4_W8_Q");
    }else if(nb==128 && nr==1024 && ng==8 && strstr(name,"attn_output_a.")) {
        if(getenv("S4_ROWS_A") && atoi(getenv("S4_ROWS_A"))!=0)return;
        value=getenv("S4_W8_A");
    }else if(nb==256 && nr==5120 && ng==1 && strstr(name,"attn_output_b.")) {
        if(getenv("S4_ROWS_B") && atoi(getenv("S4_ROWS_B"))!=0)return;
        value=getenv("S4_W8_B");
    }else return;
    int pct=value?atoi(value):55;
    if (pct<=0 || pct>100)return;
    s4_w8_fn fn=s4_w8_bind();
    if (!fn)return;
    s4_w8.fn=fn;
    s4_w8.mode=atoi(getenv("S4_W8"));
    s4_w8.keep=keep;
    int gpu=((nr/16*pct+50)/100)*16;
    s4_w8.gpu=MIN(gpu,keep);
    atomic_store_explicit(&s4_w8.success,0,memory_order_relaxed);
}

static void s4_w8_tail(const unsigned char *w,const s4h8_a *a,float *y,int nb,int nr,
                       int t,int ng,int first,int ith,int nth) {
    s4h8_w local[256];
    const int m=(nr-first)/8;
    const int count=m*ng;
    for (int id=count*ith/nth;id<count*(ith+1)/nth;id++) {
        const int g=id/m;
        const int pos=first+(id%m)*8;
        s4h8_prepare_w(local,w+(g*nr+pos)*34*nb,nb);
        for (int i=0;i<t;i+=4) {
            s4h8_apply(local,a+(g*((t+3)/4)+i/4)*nb,y+(g*t+i)*nr+pos,nb,nr,t-i);
        }
    }
}
