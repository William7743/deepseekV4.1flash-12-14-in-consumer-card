#include <mupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <atomic>
#include <cstring>
#include <string>
#include <chrono>
#include <unistd.h>

namespace {
static FILE *out=nullptr;
static std::mutex lock;
static std::atomic<unsigned long> nrecords{0},lost{0},errors{0};
static bool enabled[7];
constexpr MUpti_ActivityKind kinds[]={
    MUPTI_ACTIVITY_KIND_RUNTIME,MUPTI_ACTIVITY_KIND_DRIVER,
    MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,MUPTI_ACTIVITY_KIND_MEMCPY,
    MUPTI_ACTIVITY_KIND_MEMSET,MUPTI_ACTIVITY_KIND_SYNCHRONIZATION};
static bool status(MUptiResult r,const char *what){
    if(r==MUPTI_SUCCESS) return true;
    const char *desc=nullptr;
    muptiGetResultString(r,&desc);
    fprintf(stderr,"muPTI %s returned %d %s\n",what,int(r),desc?desc:"");
    return false;
}
void MUPTIAPI allocate(uint8_t**ptr,size_t*size,size_t*maxRecords){
    *size=4*1024*1024;
    *maxRecords=0;
    *ptr=(uint8_t*)std::aligned_alloc(64,*size);
    if(!*ptr) std::abort();
}
void MUPTIAPI complete(MUcontext ctx,uint32_t sid,uint8_t*ptr,size_t,size_t valid){
    std::lock_guard<std::mutex> guard(lock);
    MUpti_Activity *r=nullptr;
    while(valid){
        auto code=muptiActivityGetNextRecord(ptr,valid,&r);
        if(code==MUPTI_ERROR_MAX_LIMIT_REACHED)break;
        if(!status(code,"next")){++errors;break;}
        if(!r || !out)break;
        uint64_t start=0,end=0,size=0;
        uint32_t stream=0,cid=0,id=0;
        const char *name=nullptr;
        if(r->kind==MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind==MUPTI_ACTIVITY_KIND_KERNEL) {
            auto *v=(MUpti_ActivityKernel6*)r;
            start=v->start;end=v->end;stream=v->streamId;cid=v->correlationId;name=v->name;
            size=uint64_t(v->gridX)*v->gridY*v->gridZ;
            id=v->blockX*v->blockY*v->blockZ;
        } else if(r->kind==MUPTI_ACTIVITY_KIND_RUNTIME || r->kind==MUPTI_ACTIVITY_KIND_DRIVER){
            auto *v=(MUpti_ActivityAPI*)r;
            start=v->start;end=v->end;stream=v->threadId;cid=v->correlationId;id=v->cbid;
            if(muptiGetCallbackName(r->kind==MUPTI_ACTIVITY_KIND_RUNTIME?MUPTI_CB_DOMAIN_RUNTIME_API:MUPTI_CB_DOMAIN_DRIVER_API,v->cbid,&name)!=MUPTI_SUCCESS)name=nullptr;
        } else if(r->kind==MUPTI_ACTIVITY_KIND_MEMCPY){
            auto *v=(MUpti_ActivityMemcpy4*)r;
            start=v->start;end=v->end;stream=v->streamId;cid=v->correlationId;id=v->copyKind;size=v->bytes;name="copy";
        } else if(r->kind==MUPTI_ACTIVITY_KIND_MEMSET){
            auto *v=(MUpti_ActivityMemset3*)r;
            start=v->start;end=v->end;stream=v->streamId;cid=v->correlationId;size=v->bytes;name="set";
        } else if(r->kind==MUPTI_ACTIVITY_KIND_SYNCHRONIZATION){
            auto *v=(MUpti_ActivitySynchronization*)r;
            start=v->start;end=v->end;stream=v->streamId;cid=v->correlationId;id=v->type;name="sync";
        } else continue;
        ++nrecords;
        fprintf(out,"%u\t%lu\t%lu\t%u\t%u\t%u\t%lu\t%s\n",unsigned(r->kind),start,end,stream,cid,id,size,name?name:"unknown");
    }
    size_t n=0;
    if(!status(muptiActivityGetNumDroppedRecords(ctx,sid,&n),"dropped"))++errors;
    lost+=n;
    free(ptr);
}
}
extern "C" uint64_t mt_stamp(){
    uint64_t t=0;status(muptiGetTimestamp(&t),"timestamp");return t;
}
extern "C" int mt_begin(const char *path){
    if(out)return 1;
    out=fopen(path,"wx");
    if(!out){perror("muPTI open");return 2;}
    static bool registered=false;
    if(!registered){
        if(!status(muptiActivityRegisterCallbacks(allocate,complete),"register"))return 3;
        registered=true;
    }
    nrecords=lost=errors=0;
    for(unsigned i=0;i<sizeof(kinds)/sizeof(*kinds);++i){
        enabled[i]=status(muptiActivityEnable(kinds[i]),"enable");
        fprintf(stderr,"muPTI kind=%d active=%d\n",int(kinds[i]),int(enabled[i]));
    }
    fprintf(stderr,"muPTI begin %lu\n",mt_stamp());
    return 0;
}
extern "C" void mt_end(){
    if(!out)return;
    fprintf(stderr,"muPTI end %lu\n",mt_stamp());
    status(muptiActivityFlushAll(0),"flush");
    for(unsigned i=0;i<sizeof(kinds)/sizeof(*kinds);++i)
        if(enabled[i])status(muptiActivityDisable(kinds[i]),"disable");
    status(muptiActivityFlushAll(0),"flush");
    std::lock_guard<std::mutex> guard(lock);
    fclose(out);out=nullptr;
    fprintf(stderr,"muPTI records=%lu dropped=%lu errors=%lu\n",nrecords.load(),lost.load(),errors.load());
}
