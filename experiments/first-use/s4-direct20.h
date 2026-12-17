#pragma once
// The cache is private to one model and its single active graph. No token IDs
// or activations are retained. Each projection is exactly 945 4-KiB pages,
// but the GGUF payload can straddle the first and last pages.
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#define E20_MATRIX (3870720u)
#define E20_UNIT (946u*4096u)
#define E20_SLOTS 3584
struct e20_file {
    const unsigned char *data;
    int fd;
    off_t offset;
    uint64_t file_size;
};
struct e20_resident {
    int key;
    unsigned epoch;
    unsigned long long time;
};
static struct {
    struct e20_file maps[40][3];
    struct e20_resident slot[E20_SLOTS];
    int owner[40*384*3];
    unsigned char *arena;
    int cap,verify,have_long;
    int (*is_short)(void);
    unsigned epoch;
    unsigned long long stamp,requests,reads,retained,errors,checked;
    int direct,layer,prepart,prep;
    const unsigned char *pointer[3][384];
    const void *origin[3];
} e20io;
static pthread_mutex_t e20_io_lock=PTHREAD_MUTEX_INITIALIZER;
static void e20_bind_matrix(int layer,int part,const void *data) {
    struct e20_file *src=&e20io.maps[layer][part];
    if(src->data==data)return;
    if(src->data)abort(); // changing models requires a new process
    src->data=data;src->fd=-1;
    FILE *maps=fopen("/proc/self/maps","r");
    if(!maps)return;
    char line[8192],perms[5];
    while(fgets(line,sizeof(line),maps)){
        unsigned long a,b,delta,ino;
        unsigned major_id,minor_id;
        int n=0;
        if(sscanf(line,"%lx-%lx %4s %lx %x:%x %lu %n",&a,&b,perms,&delta,&major_id,&minor_id,&ino,&n)!=7||
           n<=0||line[n]!='/'||perms[0]!='r'||perms[1]!='-'||a>(uintptr_t)data||b<=(uintptr_t)data)continue;
        char *path=line+n;path[strcspn(path,"\r\n")]=0;
        if(!strstr(path,"1214-Q2_K_S-")||!strstr(path,"-of-00006.gguf"))break;
        int fd=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC);
        if(fd<0)break;
        struct stat st;
        const uint64_t first=(uintptr_t)data-a+delta;
        if(fstat(fd,&st)||st.st_ino!=ino||st.st_dev!=makedev(major_id,minor_id)||
           !S_ISREG(st.st_mode)||first+384ULL*E20_MATRIX>(uint64_t)st.st_size){close(fd);break;}
        src->fd=fd;src->offset=(off_t)first;src->file_size=st.st_size;
        break;
    }
    fclose(maps);
}
static void e20_clear_ring(void){
    if(!e20io.stamp)return;
    fprintf(stderr,"E20 ring attempts=%llu reads=%llu hits=%llu failed=%llu verified=%llu\n",
            e20io.requests,e20io.reads,e20io.retained,e20io.errors,e20io.checked);
    madvise(e20io.arena,(size_t)e20io.cap*E20_UNIT,MADV_DONTNEED);
    memset(e20io.owner,0,sizeof(e20io.owner));memset(e20io.slot,0,sizeof(e20io.slot));
    e20io.stamp=e20io.requests=e20io.reads=e20io.retained=e20io.errors=e20io.checked=0;
    e20io.direct=0;
}
static void e20_init_ring(void){
    if(e20io.cap)return;
    e20io.cap=-1;
    const char *s=getenv("E20_DIRECT");
    if(!s||sysconf(_SC_PAGESIZE)!=4096)return;
    int cap=atoi(s);
    if(cap<108||cap>E20_SLOTS)return;
    const char *lib=getenv("S4_HYBRID_LIB");if(!lib||*lib!='/')return;
    void *h=dlopen(lib,RTLD_NOW|RTLD_NOLOAD);
    if(!h)return;
    void *fn=dlsym(h,"s4_progress_graph");
    memcpy(&e20io.is_short,&fn,sizeof(fn));
    if(!e20io.is_short)return;
    e20io.arena=mmap(NULL,(size_t)cap*E20_UNIT,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    if(e20io.arena==MAP_FAILED)return;
    e20io.verify=getenv("E20_VERIFY_IO")!=NULL;
    e20io.cap=cap;
    fprintf(stderr,"E20 direct frames=%d\n",cap);
}
static void e20_preflight(int layer,int nt,const void *gate,const void *up,const void *down){
    e20_init_ring();e20io.direct=0;
    if(e20io.cap<=0)return;
    if(!e20io.is_short()){
        e20io.have_long=1;e20_clear_ring();return;
    }
    if(nt>6||!e20io.have_long||!up||!down)return;

    e20io.origin[0]=gate;e20io.origin[1]=up;e20io.origin[2]=down;
    for (int k=0;k<3;k++) {
        e20_bind_matrix(layer,k,e20io.origin[k]);
        if(e20io.maps[layer][k].fd<0)return;
    }
    e20io.direct=1;
    e20io.epoch++;
    e20io.layer=layer;
    memset(e20io.pointer,0,sizeof(e20io.pointer));
}
static const unsigned char *e20_slot_address(int slot,off_t offset){
    return e20io.arena+(size_t)slot*E20_UNIT+(offset&4095);
}
static const unsigned char *e20_get(int e,int k){
    const int layer=e20io.layer;
    const struct e20_file *src=&e20io.maps[layer][k];
    const unsigned char *raw=src->data+(size_t)e*E20_MATRIX;
    const int key=3*(layer*384+e)+k;
    const off_t file_pos=src->offset+(off_t)e*E20_MATRIX;
    const uintptr_t base=(uintptr_t)raw&~(uintptr_t)4095;
    const size_t n=(E20_MATRIX+(uintptr_t)raw-base+4095)/4096;
    pthread_mutex_lock(&e20_io_lock);
    ++e20io.requests;
    int loc=e20io.owner[key]-1;
    if(loc>=0){
        if(e20io.slot[loc].key!=key)abort();
        e20io.slot[loc].epoch=e20io.epoch;e20io.slot[loc].time=++e20io.stamp;
        ++e20io.retained;
        pthread_mutex_unlock(&e20_io_lock);
        return e20_slot_address(loc,file_pos);
    }
    pthread_mutex_unlock(&e20_io_lock);
    unsigned char resident[946];
    if (n>sizeof(resident)||mincore((void*)base,n*4096,resident))return raw;
    size_t absent=0;
    for(size_t i=0;i<n;i++)absent+=!(resident[i]&1);
    if(!absent)return raw;
    if(absent<24 || (uint64_t)(file_pos&~(off_t)4095)+n*4096>src->file_size){
        for(size_t i=0;i<n;i+=512)e20_hint_pages(src->data,E20_MATRIX,e,i/512);
        return raw;
    }
    pthread_mutex_lock(&e20_io_lock);
    unsigned long long oldest=~0ULL;
    for(int i=0;i<e20io.cap;i++){
        if(e20io.slot[i].epoch==e20io.epoch)continue;
        if(e20io.slot[i].time<oldest){
            oldest=e20io.slot[i].time;loc=i;
            if(!oldest)break;
        }
    }
    if(loc<0)abort();
    if(oldest)e20io.owner[e20io.slot[loc].key]=0;
    e20io.slot[loc].epoch=e20io.epoch;e20io.slot[loc].time=++e20io.stamp;
    e20io.slot[loc].key=key;
    pthread_mutex_unlock(&e20_io_lock);
    ssize_t actual;
    do{
        actual=pread(src->fd,e20io.arena+(size_t)loc*E20_UNIT,n*4096,file_pos&~(off_t)4095);
    }while(actual<0&&errno==EINTR);
    const unsigned char *p=e20_slot_address(loc,file_pos);
    const bool check=e20io.verify && actual==(ssize_t)n*4096;
    if(check && memcmp(raw,p,E20_MATRIX)!=0)abort();
    pthread_mutex_lock(&e20_io_lock);
    if(actual==(ssize_t)n*4096){
        e20io.owner[key]=loc+1;e20io.reads++;e20io.checked+=check;
    }else{
        ++e20io.errors;e20io.slot[loc].time=0;p=raw;
    }
    pthread_mutex_unlock(&e20_io_lock);
    return p;
}
static void e20_issue(int ith,int nth,const int *experts,int count) {
    for(int i=ith;i<count*3;i+=nth) {
        int k=i%3,e=experts[i/3];
        e20io.pointer[k][e]=e20_get(e,k);
    }
}

__attribute__((visibility("default"))) void s4_flush_session_io(void);
__attribute__((visibility("default"))) void s4_flush_session_io(void) {
    e20_clear_ring();
}

// Large prefill is allowed to stream absent CPU matrices without populating
// the common host file cache. The same view of each matrix goes through
// both the original tiled path and the original per-vector path.
static int e20_prefill_begin(int layer, const char *name, const void *data) {
    e20io.prep=0;
    if(layer<0||e20io.cap<384||!e20io.have_long||!e20io.is_short()||!getenv("E20_PRE_DIRECT"))return 0;
    const int k=strstr(name,".ffn_gate_exps.weight")?0:strstr(name,".ffn_up_exps.weight")?1:
              strstr(name,".ffn_down_exps.weight")?2:-1;
    if(k<0)return 0;
    e20_bind_matrix(layer,k,data);
    if(e20io.maps[layer][k].fd<0)return 0;
    e20io.layer=layer;e20io.epoch++;e20io.prepart=k;
    e20io.prep=1;e20io.direct=0;
    memset(e20io.pointer[k],0,sizeof(e20io.pointer[k]));
    return 1;
}

// During a plan change the GPU consumes only immutable matrix copies.
// One scratch frame belongs to each loader for the duration of this call.
__attribute__((visibility("default"))) int s4_stage_matrix20(
        void *, void *, const void *, int, int, int);
__attribute__((visibility("default"))) int s4_stage_matrix20(
        void *out, void *scratch, const void *source, int layer, int part, int expert) {
    if(layer<0 || layer>=40 || part<0 || part>=3 || expert<0 || expert>=384 ||
       !source || !scratch || !out)abort();
    const unsigned char *raw=(const unsigned char*)source+(size_t)expert*E20_MATRIX;
    if(sysconf(_SC_PAGESIZE)!=4096)goto copy;
    pthread_mutex_lock(&e20_io_lock);
    e20_bind_matrix(layer,part,source);
    const struct e20_file f=e20io.maps[layer][part];
    pthread_mutex_unlock(&e20_io_lock);
    if(f.fd<0)goto copy;
    const off_t offset=f.offset+(off_t)expert*E20_MATRIX;
    const uintptr_t address=(uintptr_t)raw&~(uintptr_t)4095;
    const size_t n=(E20_MATRIX+(offset&4095)+4095)/4096;
    unsigned char resident[946];
    if(n>sizeof(resident) || (uint64_t)(offset&~(off_t)4095)+n*4096>f.file_size ||
       mincore((void*)address,4096*n,resident))goto copy;
    int misses=0;
    for(size_t i=0;i<n && misses<24;i++)misses+=!(resident[i]&1);
    if(misses<24)goto copy;
    ssize_t r;
    do {
        r=pread(f.fd,scratch,n*4096,offset&~(off_t)4095);
    } while(r<0 && errno==EINTR);
    if(r==(ssize_t)n*4096){
        memcpy(out,(const unsigned char*)scratch+(offset&4095),E20_MATRIX);
        if(getenv("E20_VERIFY_IO") && memcmp(raw,out,E20_MATRIX))abort();
        return 1;
    }
copy:
    memcpy(out,raw,E20_MATRIX);
    return 0;
}
