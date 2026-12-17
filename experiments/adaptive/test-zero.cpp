#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>
static int loaded(void *ptr,size_t n){
    auto ps=sysconf(_SC_PAGESIZE);
    auto x=uintptr_t(ptr);
    auto head=x%ps;
    std::vector<unsigned char> v((n+head+ps-1)/ps);
    if(mincore((void*)(x-head),n+head,v.data()))std::abort();
    int count=0;for(auto c:v)count+=int(c&1u);
    return count;
}
int main(){
    const size_t n=(size_t(80)<<20)+760;
    auto type=ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t b=ggml_backend_buft_alloc_buffer(type,n);
    if(!b)return 12;
    auto p=(unsigned char*)ggml_backend_buffer_get_base(b);
    ggml_backend_buffer_clear(b,0xa5);
    int before=loaded(p,n);
    ggml_tensor t{};
    t.type=GGML_TYPE_I8;
    t.data=p;t.buffer=b;t.ne[0]=n;t.ne[1]=t.ne[2]=t.ne[3]=1;
    t.nb[0]=1;t.nb[1]=t.nb[2]=t.nb[3]=n;
    ggml_backend_tensor_memset(&t,0,139, n-446);
    int mid=loaded(p,n);
    for(size_t j=0;j<n;j++)if(p[j]!=(j<139||j>=n-307?0xa5:0))return 13;
    ggml_backend_tensor_memset(&t,0xc1,171, n-2000);
    if(p[170]||p[171]!=0xc1||p[n-1829])return 14;
    ggml_backend_buffer_clear(b,0);
    int after=loaded(p,n);
    for(size_t j=0;j<n;j++)if(p[j])return 15;
    ggml_backend_buffer_free(b);
    bool lazy=getenv("S4_LAZY_ZERO")!=nullptr;
    std::printf("lazy %d resident pages before=%d partial=%d after=%d correct=1\n",int(lazy),before,mid,after);
    if(lazy&&(after>2||mid>3))return 16;
    if(!lazy&&after!=before)return 17;
    return 0;
}
