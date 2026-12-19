#pragma once
// Single-slot short verification only. Same 16-row MMA kernels, one
// original output destination per logical row, even in a paired launch.
namespace s4q {
struct Dest76 { int at[72]; };
template<int nb>
__global__ void merged76(const Tile16 *__restrict__ q,const A *__restrict__ x,
                         float *y,Batch single,Duos32 paired,Dest76 rows,int ns) {
    if(int(blockIdx.y)<ns)
        one32<nb,128>(q,x,y,single,rows.at[blockIdx.y]);
    else
        paired32<nb,128,1>(q,x,y,paired,ns);
}
}

static unsigned long long matches76=0,dispatch76=0,compared76=0,borrowed76=0;
static bool held76=false;

template<int nb>
static bool pair76(const Route *r,int n,float *output) {
    if(n<2 || n>72 || option("S76_PAIR",0)!=1 || !s4_progress_graph())return false;
    constexpr int nr=nb==20 ? 2304:5120;
    s4q::Duos32 duos={};
    s4q::Dest76 dest={};
    Batch one={};
    bool assigned[72]={};
    int np=0,ns=0;
    for(int a=0;a<n;++a) {
        if(assigned[a])continue;
        int b=a+1;
        while(b<n && (assigned[b] || r[a].slot!=r[b].slot))++b;
        if(b<n) {
            assigned[b]=true;
            duos.jobs[np++]={r[a].slot,r[a].x,r[b].x,a,b};
        } else {
            dest.at[ns]=a;
            one.r[ns++]=r[a];
        }
    }
    if(2*np+ns!=n)std::abort();
    if(np<2)return false;
    s4q::merged76<nb><<<dim3(nr/64,ns+np),128,0,cache.st>>>(
        cache.weights,cache.dx,output,one,duos,dest,ns);
    CK(musaGetLastError());
    ++dispatch76;
    matches76+=np;
    if(option("S76_CHECK",0)==1) {
        // The pinned and device scratch arrays each hold max_batch*5120
        // floats. These regions are outside the working and pack-check rows.
        static_assert(max_batch>=640,"audit scratch");
        Batch ref={};
        std::copy_n(r,n,ref.r);
        float *gpu=cache.device_y+5120*320;
        float *gold=cache.out+5120*400;
        float *copy=cache.out+5120*480;
        size_t bytes=size_t(n)*nr*sizeof(float);
        s4q::tensor16<nb,128><<<dim3(nr/64,n),128,0,cache.st>>>(cache.weights,cache.dx,gpu,ref);
        CK(musaGetLastError());
        CK(musaMemcpyAsync(gold,gpu,bytes,musaMemcpyDeviceToHost,cache.st));
        if(output==cache.device_y)
            CK(musaMemcpyAsync(copy,output,bytes,musaMemcpyDeviceToHost,cache.st));
        else if(output!=cache.dout)std::abort();
        CK(musaStreamSynchronize(cache.st));
        if(std::memcmp(gold,output==cache.device_y ? copy : cache.out,bytes)) {
            fprintf(stderr,"V76 device row mismatch nb=%d n=%d\n",nb,n);
            std::abort();
        }
        compared76+=size_t(n)*nr;
    }
    return true;
}

// The submitting host leader owns cache.mutex. Keep it through the final
// read barrier. A rejected layout leaves the old complete() path untouched.
extern "C" __attribute__((visibility("default"))) int
s76_borrow(const float **out,const int *ids,int positions,int expected) {
    if(held76 || !out || !ids || positions<2 || positions>6 || expected<=0 ||
       cache.n!=expected || cache.n>6*positions || cache.width!=5120 ||
       cache.shadow || cache.pages.count || cache.check_groups || cache.group_count ||
       s32.apply || cache.gate_output || !cache.out || !s4_progress_graph())return 0;
    bool seen[36]={};
    for(int j=0;j<cache.n;++j) {
        int id=cache.order[j];
        if(id<0 || id>=positions*6 || seen[id] || ids[id]<0)return 0;
        seen[id]=true;
    }
    for(int j=0;j<positions*6;++j)if(seen[j]!=(ids[j]>=0))return 0;
    CK(musaStreamSynchronize(cache.st));
    for(int j=0;j<cache.n;++j)out[cache.order[j]]=cache.out+size_t(j)*5120;
    held76=true;
    borrowed76+=cache.n;
    return 1;
}
extern "C" __attribute__((visibility("default"))) void s76_release() {
    if(!held76)std::abort();
    held76=false;
    cache.mutex.unlock();
}

static void report_gpu76() {
    if(dispatch76 || borrowed76)
        fprintf(stderr,"G76 launches=%llu pairs=%llu checked=%llu borrowed=%llu\n",
                dispatch76,matches76,compared76,borrowed76);
    dispatch76=matches76=compared76=borrowed76=0;
}
