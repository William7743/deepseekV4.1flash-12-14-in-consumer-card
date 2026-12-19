#pragma once
#include "pack70.cuh"

// Single slot and a single outstanding gate/up launch, serialized by cache.mutex.
// No extra weight copies or permanent VRAM allocations.
static int c70_layer=-1;
static unsigned long long c70_calls=0,c70_rows=0,c70_proofs=0,c70_back=0;
static bool c70_begin(int layer,int t,bool join) {
    if(c70_layer!=-1) std::abort();
    if(!join || t<2 || t>6 || !s4_progress_graph() || !cache.device_y || cache.shadow ||
       cache.check_groups || cache.group_count || option("E32_PAIR",0) ||
       cache.pages.count || option("S70_FUSE",0)!=1)return false;
    c70_layer=layer;
    return true;
}
static void c70_restore() {
    if(c70_layer<0)return;
    // A gate launch can be followed by an ineligible CPU fusion pattern.
    // In that case the ordinary consumer still needs the two host matrices.
    CK(musaMemcpyAsync(cache.out,cache.device_y,size_t(cache.n)*cache.width*sizeof(float),
                       musaMemcpyDeviceToHost,cache.st));
    c70_layer=-1;
    ++c70_back;
}

// Called by the same thread that holds the pending gate launch. The original
// assignment, the physical slot of each matrix and the down weight must agree.
extern "C" __attribute__((visibility("default"))) int
s70_finish_route(int layer, const void *down, const int *ids, int positions,
                 float *gate_out, float *up_out, unsigned char *check_pack) {
    if (c70_layer<0 || c70_layer!=layer || positions<2 || positions>6 ||
        !down || cache.keys[layer][2]!=down || cache.width!=2304 ||
        !cache.gate_output || cache.n<2 || (cache.n&1) || cache.n>72 ||
        !cache.device_y || cache.pages.count || s32.apply || cache.group_count) return 0;
    const int groups=cache.n/2;
    Batch b={};
    bool marked[36]={};
    for(int r=0;r<groups;++r) {
        const int pos=cache.order[r];
        if(pos<0 || pos>=6*positions || marked[pos] || cache.order[r+groups]!=pos) return 0;
        const int e=ids[pos];
        if(e<0 || e>=E) return 0;
        const auto &entry=cache.slots[layer][e];
        if(entry.slot<0 || entry.resident!=7 || cache.routes[r].slot!=3*entry.slot ||
           cache.routes[r+groups].slot!=3*entry.slot+1 ||
           cache.routes[r].x!=pos/6 || cache.routes[r+groups].x!=pos/6) return 0;
        marked[pos]=true;
        b.r[r]={3*entry.slot+2,r};
    }
    for(int p=0;p<6*positions;++p)if(marked[p]!=(ids[p]>=0))return 0;
    static_assert(max_batch>=256, "proof staging needs spare host rows");
    float *mirror=cache.out+5120*72;
    A *gold=reinterpret_cast<A *>(cache.out+5120*144);
    c70_pack<<<9*groups,256,0,cache.st>>>(cache.device_y,cache.dx,groups);
    CK(musaGetLastError());
    s4q::tensor16<9,128><<<dim3(5120/64,groups),128,0,cache.st>>>(
        cache.weights,cache.dx,cache.dout,b);
    CK(musaGetLastError());
    if(check_pack) {
        CK(musaMemcpyAsync(mirror,cache.device_y,size_t(cache.n)*2304*sizeof(float),
                           musaMemcpyDeviceToHost,cache.st));
        CK(musaMemcpyAsync(gold,cache.dx,size_t(groups)*9*sizeof(A),
                           musaMemcpyDeviceToHost,cache.st));
        CK(musaStreamSynchronize(cache.st));
        for(int j=0;j<groups;j++) {
            const int id=cache.order[j];
            std::memcpy(gate_out+id*2304,mirror+j*2304,2304*sizeof(float));
            std::memcpy(up_out+id*2304,mirror+(j+groups)*2304,2304*sizeof(float));
            std::memcpy(check_pack+id*9*sizeof(A),gold+j*9,9*sizeof(A));
        }
        c70_proofs+=groups;
    }
    c70_layer=-1;
    cache.n=groups;
    cache.width=5120;
    cache.gate_output=nullptr;
    ++c70_calls;
    c70_rows+=groups;
    return groups;
}
static void c70_report() {
    if(c70_calls || c70_back)
        std::fprintf(stderr,"C70 fused=%llu rows=%llu audit=%llu fallback=%llu\n",
                     c70_calls,c70_rows,c70_proofs,c70_back);
    c70_calls=c70_rows=c70_proofs=c70_back=0;
}
