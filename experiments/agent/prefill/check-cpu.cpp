#include "ggml.h"
#include "ggml-cpu.h"
#include "tiled/tiled.h"
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>
struct ggml_compute_params {int ith,nth; size_t wsize; void *wdata; void *tp; bool use_ref;};
static ggml_tensor tensor(void *p, ggml_type type, int n0,int n1,int n2) {
    ggml_tensor r{};
    r.type=type;r.data=p;
    r.ne[0]=n0;r.ne[1]=n1;r.ne[2]=n2;r.ne[3]=1;
    r.nb[0]=ggml_type_size(type);r.nb[1]=ggml_row_size(type,n0);
    r.nb[2]=r.nb[1]*n1;r.nb[3]=r.nb[2]*n2;
    return r;
}
extern "C" double verify_cpu(const void *w,const void *x,float *y,int nb,int nr,int experts,int rows) {
    constexpr int nth=14;
    auto weight=tensor(const_cast<void*>(w),GGML_TYPE_Q2_K,nb*256,nr,experts);
    auto act=tensor(const_cast<void*>(x),GGML_TYPE_Q8_K,nb*256,1,experts*rows);
    auto dst=tensor(y,GGML_TYPE_F32,nr,1,experts*rows);
    dst.src[0]=&weight;dst.src[1]=&act;
    const size_t size=ggml_tiled_wdata_size(nth,&dst);
    char *scratch=nullptr;
    if (!size || posix_memalign((void**)&scratch,64,size)) std::abort();
    std::vector<int32_t> map(2*experts*rows);
    for (int i=0;i<experts*rows;i++) map[i*2+1]=i;
    std::memset(y,0xff,size_t(experts)*rows*nr*4);
    std::vector<double> times;
    for (int rep=0;rep<3;rep++) {
        double begin=omp_get_wtime();
        #pragma omp parallel num_threads(nth)
        {
            ggml_compute_params p{};
            p.ith=omp_get_thread_num();p.nth=omp_get_num_threads();
            if (p.nth!=nth) std::abort();
            for (int e=0;e<experts;e++)
                if (!ggml_compute_forward_mul_mat_id_tiled(&p,&dst,e,rows,map.data()+2*e*rows,scratch))
                    std::abort();
        }
        times.push_back(1000*(omp_get_wtime()-begin));
    }
    std::sort(times.begin(),times.end());
    std::free(scratch);
    return times[1];
}
