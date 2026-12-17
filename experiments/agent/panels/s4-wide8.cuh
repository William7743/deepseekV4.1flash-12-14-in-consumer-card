#pragma once
// The decode path already stores the leading query rows and the whole A
// and B projections. Reuse its padded 16-row layout for prompt processing.
// Called with dense_mutex held and only for an immutable mapped model.
namespace s4wide {
struct Q { half d; int8_t q[32]; };
static_assert(sizeof(Q)==34);
struct V { int q[8]; };
struct Pool {
    musaStream_t stream=nullptr;
    Q *raw=nullptr;
    V *data=nullptr;
    float *ds=nullptr,*out=nullptr,*host=nullptr;
    int amax=0, ymax=0;
    void clear(){
        if(stream)CK(musaStreamSynchronize(stream));
        if(raw)CK(musaFree(raw));
        if(data)CK(musaFree(data));
        if(ds)CK(musaFree(ds));
        if(out)CK(musaFree(out));
        if(host)CK(musaFreeHost(host));
        if(stream)CK(musaStreamDestroy(stream));
        stream=nullptr;raw=nullptr;data=nullptr;ds=nullptr;out=nullptr;host=nullptr;
        amax=ymax=0;
    }
    bool size(int na,int ny) {
        if(na<=amax && ny<=ymax && stream)return true;
        na=std::max(na,amax);ny=std::max(ny,ymax);
        clear();
        if(musaStreamCreateWithFlags(&stream,musaStreamNonBlocking)!=musaSuccess ||
           musaMalloc((void**)&raw,size_t(na)*34)!=musaSuccess ||
           musaMalloc((void**)&data,size_t(na)*32)!=musaSuccess ||
           musaMalloc((void**)&ds,size_t(na)*4)!=musaSuccess ||
           musaMalloc((void**)&out,size_t(ny)*4)!=musaSuccess){
            musaGetLastError();clear();return false;
        }
        amax=na;ymax=ny;return true;
    }
    bool prepare_host() {
        if(host)return true;
        if(musaHostAlloc((void**)&host,size_t(ymax)*sizeof(float),musaHostAllocDefault)==musaSuccess)
            return true;
        musaGetLastError();
        host=nullptr;
        return false;
    }
};
static Pool pool;
__global__ void pack(const Q *__restrict__ x,V *__restrict__ data,
                     float *__restrict__ scales,int nb,int nt,int count) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=count)return;
    int k=id%nb, token=id/nb;
    int offset=(token/nt*nb+k)*nt+token%nt;
    V v;
    __builtin_memcpy(&v,x[id].q,32);
    data[offset]=v;
    scales[offset]=__half2float(x[id].d);
}

// Each 8-lane group owns four output rows spaced 4 apart. Each lane
// computes one exact 4-byte partial chain over K, the same eight FP32
// accumulators per output as the host. No intermediate half rounding.
template<int T,int B,int U>
__global__ void mul16(const int2 *__restrict__ w,const half *__restrict__ scales,
                      const V *__restrict__ x,const float *__restrict__ xd,
                      float *__restrict__ out,int nb,int padded,int rows,int nt) {
    const int e=threadIdx.x&7,r=(threadIdx.x>>3)&3;
    const int ch=blockIdx.z;
    const int token=blockIdx.y*T*(B/32)+(threadIdx.x/32);
    const int w0=(ch*(padded/16)+blockIdx.x)*nb;
    const int lane=(e/4)*32+4*r+(e&3);
    float acc[4][T]={};
#pragma unroll U
    for(int k=0;k<nb;k++){
        // Pairs (r,r+8) and (r+4,r+12) occupy two int2 fragments.
        int2 lo=w[(w0+k)*64+lane],hi=w[(w0+k)*64+lane+16];
        int q[4]={lo.x,hi.x,lo.y,hi.y};
        half ds[4];
        __builtin_memcpy(ds,scales+(w0+k)*16+r*4,8);
        int a[T];float d[T];
#pragma unroll
        for(int j=0;j<T;j++) {
            int t=token+j*(B/32);
            int pos=(ch*nb+k)*nt+(t<nt?t:0);
            a[j]=x[pos].q[e];d[j]=xd[pos];
        }
#pragma unroll
        for(int i=0;i<4;i++){
            float scale=__half2float(ds[i]);
#pragma unroll
            for(int j=0;j<T;j++){
                int p=__dp4a(q[i],a[j],0);
                acc[i][j]=fmaf(scale*d[j],float(p),acc[i][j]);
            }
        }
    }
#pragma unroll
    for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<T;j++){
            float v=acc[i][j];
#pragma unroll
            for(int shift=4;shift;shift>>=1)v+=__shfl_xor_sync(0xffffffffu,v,shift,8);
            int t=token+j*(B/32);
            if(e==0 && t<nt)out[(ch*nt+t)*rows+blockIdx.x*16+r+4*i]=v;
        }
    }
}
template<int T,int B,int U>
static void run(const s4_bridge *entry,int nb,int nr,int ng,int nt) {
    constexpr int M=T*B/32;
    dim3 grid(nr/16,(nt+M-1)/M,ng);
    int padded=s4mm::pad(entry->rows);
    auto w=(const int2*)entry->device_weights;
    auto ws=(const half*)(w+size_t(padded)*nb*ng*4);
    mul16<T,B,U><<<grid,B,0,pool.stream>>>(w,ws,pool.data,pool.ds,pool.out,nb,padded,nr,nt);
}
} // namespace s4wide
extern "C" __attribute__((visibility("default"))) int s4_wide8(int mode, const void *raw,
        const void *input,float *y,int blocks,int rows,int total,int nt,int ng,int keep) {
    if(!raw || !input || !y || nt<1 || nt>2048 || rows<16 || rows%16 || rows>keep ||
       keep>total || keep%16 || keep*ng>32768 ||
       !((blocks==40 && total==32768 && ng==1) ||
         (blocks==128 && total==1024 && ng==8 && keep==total) ||
         (blocks==256 && total==5120 && ng==1 && keep==total)))return 0;
    std::lock_guard<std::mutex> guard(dense_mutex);
    using namespace s4wide;
    int na=blocks*nt*ng,ny=rows*nt*ng;
    if(musaSetDevice(0)!=musaSuccess || !pool.size(na,ny))return 0;
    auto it=entries.find(raw);
    if(it!=entries.end() && (!it->second || it->second->rows!=keep ||
       !it->second->w || it->second->w->planes!=ng || it->second->w->blocks!=blocks))return 0;
    if(it==entries.end()) {
        size_t free=0,capacity=0;
        if(musaMemGetInfo(&free,&capacity)!=musaSuccess ||
           free<size_t(blocks)*s4mm::pad(keep)*ng*34+size_t(blocks)*keep*34+size_t(512)*1024*1024)return 0;
        auto ref=std::make_unique<dense_entry>();
        ref->rows=keep;ref->source=raw;
        ref->w=s4d_attach_q8(raw,blocks,keep,ng);
        if (!ref->w)return 0;
        entries.emplace(raw,std::move(ref));
    }
    auto entry=entries.at(raw)->w;
    auto st=pool.stream;
    CK(musaMemcpyAsync(pool.raw,input,size_t(na)*34,musaMemcpyHostToDevice,st));
    pack<<<(na+255)/256,256,0,st>>>(pool.raw,pool.data,pool.ds,blocks,nt,na);
    CK(musaGetLastError());
    switch(mode) {
        case 1:run<4,128,1>(entry,blocks,rows,ng,nt);break;
        case 2:run<4,128,2>(entry,blocks,rows,ng,nt);break;
        case 3:run<4,256,1>(entry,blocks,rows,ng,nt);break;
        case 4:run<2,128,1>(entry,blocks,rows,ng,nt);break;
        case 5:run<2,256,2>(entry,blocks,rows,ng,nt);break;
        case 6:run<8,128,1>(entry,blocks,rows,ng,nt);break;
        case 7:run<4,64,1>(entry,blocks,rows,ng,nt);break;
        default:run<4,128,1>(entry,blocks,rows,ng,nt);break;
    }
    CK(musaGetLastError());
    const bool contiguous=rows<total && !std::getenv("S4_W8_ORIGINAL_COPY") && pool.prepare_host();
    if(contiguous) {
        CK(musaMemcpyAsync(pool.host,pool.out,size_t(ny)*4,musaMemcpyDeviceToHost,st));
    }else if(rows==total){
        CK(musaMemcpyAsync(y,pool.out,size_t(ny)*4,musaMemcpyDeviceToHost,st));
    }else{
        CK(musaMemcpy2DAsync(y,total*4,pool.out,rows*4,rows*4,ng*nt,musaMemcpyDeviceToHost,st));
    }
    CK(musaStreamSynchronize(st));
    // Only this leader writes the prefix, while the host team owns the tail.
    if(contiguous) {
        for (int j=0;j<ng*nt;j++)
            std::memcpy(y+size_t(j)*total,pool.host+size_t(j)*rows,size_t(rows)*sizeof(float));
    }
    return 1;
}
static void s4_wide_clear(){
    s4wide::pool.clear();
}
