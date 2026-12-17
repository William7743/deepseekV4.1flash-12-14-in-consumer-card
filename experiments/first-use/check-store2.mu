#include "tensor-q2.cuh"
namespace s4q {
template <int nb, int B>
__global__ void compact16(const Tile16 *__restrict__ q, const A *__restrict__ x, float *y, Batch b) {
    const int nr = nPer / 4 / nb;
    int l = threadIdx.x % 32, tile = blockIdx.x * (B / 32) + threadIdx.x / 32;
    const Route key = b.r[blockIdx.y];
    const A *X = x + key.x * nb;
    const uint64_t pos = (uint64_t(key.slot) * (nr / 16) + tile) * nb;
    float v[4] = {};
    const int row = l / 8, lane = l % 8, kpart = l % 4, group = l / 4;
#pragma unroll 1
    for (int k = 0; k < nb; k++) {
        const A &a = X[k];
        const Tile16 &w = q[pos + k];
        fragment<matrix_a, 16, 8, 16, signed char, row_major> aa;
        fragment<matrix_b, 16, 8, 16, signed char, col_major> bb;
        fragment<accumulator, 16, 8, 16, int> c;
        fill_fragment(c, 0);
        int bits = w.mn[l];
        int2 dd, dm;
        __builtin_memcpy(&dd, w.d[row], 8);
        __builtin_memcpy(&dm, w.dm[row], 8);
#pragma unroll
        for (int h = 0; h < 4; h++) {
            int raw[2];
            uint16_t sc[2];
            __builtin_memcpy(raw, &w.q[h][l], 8);
            __builtin_memcpy(sc, w.sc[h][group], 4);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int i = 8 * (h / 2) + (h & 1) + 2 * j;
                int z[2];
#pragma unroll
                for (int rr = 0; rr < 2; rr++)
                    z[rr] = ((raw[rr] >> (2 * j)) & 0x03030303) * ((sc[rr] >> (4 * j)) & 15);
                int act;
                __builtin_memcpy(&act, a.q + 16 * i + kpart * 4, 4);
                if (group != kpart + 4 * (h & 1))
                    act = 0;
                __builtin_memcpy(&aa.x[0], z, 8);
                __builtin_memcpy(&bb.x[0], &act, 4);
                mma_sync(c, aa, bb, c);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = ((const unsigned char *)&bits)[j];
            int neg = (m & 15) * a.sums[lane * 2] + (m >> 4) * a.sums[lane * 2 + 1];
            float d = a.d * __half2float(((half *)&dd)[j]);
            float md = -a.d * __half2float(((half *)&dm)[j]);
            v[j] = fmaf(md, float(neg), v[j]);
            v[j] = fmaf(d, float(c.x[j]), v[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int s = 4; s; s >>= 1)
            v[j] += __shfl_xor_sync(0xffffffffu, v[j], s, 8);
    }
    // Keep the exact lane-zero reductions, then collect one contiguous row.
    float picked=0;
#pragma unroll
    for(int j=0;j<4;j++){
        const float a=__shfl_sync(0xffffffffu,v[j],(l%4)*8,32);
        if (l/4==j)picked=a;
    }
    if(l<16)y[blockIdx.y*nr+tile*16+l]=picked;
}


}
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" void ggml_vec_dot_q2_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_cpu_init();

template <int nb> int verify(int count, int offset) {
    constexpr int nr = 46080 / nb;
    constexpr int items = nr * nb;
    const int nout = count * nr;
    std::vector<Q2> w(items * count);
    std::vector<A> x(nb * count);
    std::vector<float> y(nout), ref(nout);
    uint32_t seed = nb * 101 + count;
    auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (auto &b : w) {
        for (auto &v : b.sc)
            v = random();
        for (auto &v : b.q)
            v = random();
        b.d = __float2half((random() % 19 + 1) * .0007f);
        b.dm = __float2half((random() % 17 + 1) * .0004f);
    }
    for (auto &b : x) {
        b.d = (random() % 26 + 1) * .0004f;
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) {
                int q = int(random() % 255) - 127;
                b.q[j * 16 + k] = q;
                sum += q;
            }
            b.sums[j] = sum;
        }
    }
    // Reverse the slot order, and repeat some activation indices like a gate operation.
    s4q::PageIds ids = {};
    Batch tasks = {};
    for (int i = 0; i < count; i++) {
        ids.v[i] = offset + count - 1 - i;
        int xi = (i + 3) % count;
        if (nb == 20 && count >= 3)
            xi /= 3;
        tasks.r[i] = {ids.v[i], xi};
        for (int r = 0; r < nr; r++)
            ggml_vec_dot_q2_K_q8_K(nb * 256, ref.data() + i * nr + r, 0, w.data() + i * items + r * nb, 0,
                                   x.data() + xi * nb, 0, 1);
    }
    Q2 *in = nullptr;
    A *act = nullptr;
    float *out = nullptr;
    s4q::Tile16 *packed = nullptr;
    CK(musaMalloc((void **)&in, w.size() * sizeof(Q2)));
    CK(musaMalloc((void **)&act, x.size() * sizeof(A)));
    CK(musaMalloc((void **)&packed, size_t(count + offset) * items * 84));
    float *cpu=nullptr;
    CK(musaHostAlloc((void **)&cpu,size_t(nout)*sizeof(float),musaHostAllocMapped));
    CK(musaHostGetDevicePointer((void **)&out,cpu,0));
    CK(musaMemcpy(in, w.data(), w.size() * sizeof(Q2), musaMemcpyHostToDevice));
    CK(musaMemcpy(act, x.data(), x.size() * sizeof(A), musaMemcpyHostToDevice));
    s4q::transform_small<<<dim3(2 * items / 128, count), 128>>>(in, packed, nb, nr, ids);
    CK(musaDeviceSynchronize());
    int ne=0;
    for(int mode=0;mode<4;mode++){
        auto run=[&](){
            if(mode==0) s4q::tensor16<nb,128><<<dim3(nr/64,count),128>>>(packed,act,out,tasks);
            if(mode==1) s4q::compact16<nb,128><<<dim3(nr/64,count),128>>>(packed,act,out,tasks);
            if(mode==2) s4q::compact16<nb,64><<<dim3(nr/32,count),64>>>(packed,act,out,tasks);
            if(mode==3) s4q::tensor16<nb,64><<<dim3(nr/32,count),64>>>(packed,act,out,tasks);
        };
        memset(cpu,0,nout*4);
        run();
        CK(musaDeviceSynchronize());
        if(!mode)memcpy(y.data(),cpu,nout*4);
        int bad=0;
        for (int i=0;i<nout;i++)if(memcmp(ref.data()+i,cpu+i,4)||memcmp(y.data()+i,cpu+i,4))bad++;
        ne+=bad;
        std::vector<double> v;
        for(int b=0;b<7;b++){
            const auto start=std::chrono::steady_clock::now();
            for(int r=0;r<15;r++)run();
            CK(musaDeviceSynchronize());
            v.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/15.);
        }
        std::sort(v.begin(),v.end());
        printf("Q2 %d %d %d %.3f %.3f %d\n",nb,count,mode,v[3],v[5],bad);fflush(stdout);
    }
    CK(musaFreeHost(cpu));
    CK(musaFree(in));
    CK(musaFree(packed));
    CK(musaFree(act));
    return ne;
}
int main() {
    ggml_cpu_init();
    int errors = 0;
    for (int n : {1,6,12,18,24,30,36,48,60}) {
        errors += verify<9>(n, 0);
        errors += verify<20>(n, 0);
    }
    if (getenv("S4_LARGE_TEST")) {
        errors += verify<9>(3, 1120);
        errors += verify<20>(3, 1120);
    }
    printf("Q2 packed checks: %s\n", errors ? "FAIL" : "PASS");
    return errors != 0;
}
