#include <musa_runtime.h>
#include <musa_fp16.h>
#include <mma.h>
#include <vector>
#include <cstdint>
#include <cstdio>
#include "../bridge/s4-bridge.h"
#include <mutex>
#include <memory>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#define CK(r)                                                                                                  \
    do {                                                                                                       \
        auto err = (r);                                                                                        \
        if (err != musaSuccess) {                                                                              \
            fprintf(stderr, "MUSA line %d: %s\n", __LINE__, musaGetErrorString(err));                          \
            std::abort();                                                                                      \
        }                                                                                                      \
    } while (0)
namespace s4mm {
using namespace mtmusa::wmma;
struct alignas(16) A8 {
    int v[8];
};
struct Q {
    half d;
    signed char q[32];
};
static_assert(sizeof(Q) == 34);
template <int M, int nb, int UNROLL, int B>
__global__ void gemv16(const int *__restrict__ weights, const half *__restrict__ ds, const A8 *__restrict__ act,
                       const half *__restrict__ sx, float *y, int nr, int t, int npad, int start_tile) {
    constexpr int R = M / 4;
    const int l = threadIdx.x % 32;
    const int tile = start_tile + blockIdx.x * (B / 32) + threadIdx.x / 32;
    const int row = l / 8, col = l % 8;
    const int et = (blockIdx.y * (npad / M) + tile) * nb;
    float v[R] = {};
    const int ai = (blockIdx.y * t + ((l / 4) < t ? l / 4 : 0)) * nb;
    const int xi = (blockIdx.y * t + (col < t ? col : 0)) * nb;
#pragma unroll UNROLL
    for (int i = 0; i < nb; i++) {
        int p = (et + i) * M * 8 + l * (M / 8);
        int a0[M / 8], a1[M / 8];
        __builtin_memcpy(a0, weights + p, M / 2);
        __builtin_memcpy(a1, weights + p + M * 4, M / 2);
        const auto &aa = act[ai + i];
        int x0 = aa.v[l % 4], x1 = aa.v[l % 4 + 4];
        const float dx = __half2float(sx[xi + i]);
        fragment<matrix_a, M, 8, 16, signed char, row_major> a;
        fragment<matrix_b, M, 8, 16, signed char, col_major> b;
        fragment<accumulator, M, 8, 16, int> c;
        fill_fragment(c, 0);
        __builtin_memcpy(&a.x[0], a0, M / 2);
        __builtin_memcpy(&b.x[0], &x0, 4);
        mma_sync(c, a, b, c);
        __builtin_memcpy(&a.x[0], a1, M / 2);
        __builtin_memcpy(&b.x[0], &x1, 4);
        mma_sync(c, a, b, c);
        half bits[R];
        __builtin_memcpy(bits, ds + (et + i) * M + row * R, sizeof(bits));
#pragma unroll
        for (int j = 0; j < R; j++)
            v[j] = fmaf(dx * __half2float(bits[j]), float(c.x[j]), v[j]);
    }
    __shared__ float tmp[B * R];
#pragma unroll
    for (int j = 0; j < R; j++)
        tmp[j * B + threadIdx.x] = v[j];
    __syncthreads();
    for (int e = l; e < M * t; e += 32) {
        int rr = e % M, tok = e / M, lane = (rr % 4) * 8 + tok, j = rr / 4;
        if (tile * M + rr < nr)
            y[(blockIdx.y * t + tok) * nr + tile * M + rr] = tmp[j * B + (threadIdx.x / 32) * 32 + lane];
    }
}

template <int M, int nb, int W>
__global__ void legacy(const int *__restrict__ weights, const half *__restrict__ ds, const A8 *__restrict__ act,
                       const half *__restrict__ sx, float *y, int nr, int t, int npad) {
    constexpr int R = M / 4;
    const int l = threadIdx.x % 32;
    const int tile = blockIdx.x;
    const int p0 = threadIdx.x / 32;
    const int row = l / 8, col = l % 8;
    const int et = (blockIdx.y * (npad / M) + tile) * nb;
    float v[R] = {};
    const int ai = (blockIdx.y * t + ((l / 4) < t ? l / 4 : 0)) * nb;
    const int xi = (blockIdx.y * t + (col < t ? col : 0)) * nb;
#pragma unroll 2
    for (int i = p0; i < nb; i += W) {
        int p = (et + i) * M * 8 + l * (M / 8);
        int a0[M / 8], a1[M / 8];
        __builtin_memcpy(a0, weights + p, M / 2);
        __builtin_memcpy(a1, weights + p + M * 4, M / 2);
        const auto &aa = act[ai + i];
        int x0 = aa.v[l % 4], x1 = aa.v[l % 4 + 4];
        const float dx = __half2float(sx[xi + i]);
        fragment<matrix_a, M, 8, 16, signed char, row_major> a;
        fragment<matrix_b, M, 8, 16, signed char, col_major> b;
        fragment<accumulator, M, 8, 16, int> c;
        fill_fragment(c, 0);
        __builtin_memcpy(&a.x[0], a0, M / 2);
        __builtin_memcpy(&b.x[0], &x0, 4);
        mma_sync(c, a, b, c);
        __builtin_memcpy(&a.x[0], a1, M / 2);
        __builtin_memcpy(&b.x[0], &x1, 4);
        mma_sync(c, a, b, c);
        half bits[R];
        __builtin_memcpy(bits, ds + (et + i) * M + row * R, sizeof(bits));
#pragma unroll
        for (int j = 0; j < R; j++)
            v[j] = fmaf(dx * __half2float(bits[j]), float(c.x[j]), v[j]);
    }
    __shared__ float parts[W][M * 8 + 1];
#pragma unroll
    for (int j = 0; j < R; j++)
        parts[p0][j * 32 + l] = v[j];
    __syncthreads();
    const int sub = threadIdx.x % W;
    for (int idx = threadIdx.x / W; idx < M * t; idx += 32) {
        int tok = idx / M, rr = idx % M, slot = rr / 4 * 32 + (rr % 4) * 8 + tok;
        float s = parts[sub][slot];
#pragma unroll
        for (int m = W / 2; m; m >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, m, W);
        if (sub == 0)
            y[(blockIdx.y * t + tok) * nr + tile * M + rr] = s;
    }
}

template <int M> __global__ void convert(const Q *w, int *packed, half *ds, int nb, int nr, int npad) {
    const int id = (blockIdx.x * blockDim.x + threadIdx.x);
    if (id >= nb * npad * 32 / M)
        return;
    const int l = id % 32, g = id / 32 / nb, k = (id / 32) % nb;
    const int j = (id / 32) * 8 * M + l * (M / 8);
    int a[M / 8] = {}, b[M / 8] = {};
#pragma unroll
    for (int i = 0; i < M / 8; i++) {
        const int r = g * M + l / 4 + 8 * i;
        if (r < nr) {
            const Q &q = w[r * nb + k];
            __builtin_memcpy(&a[i], q.q + l % 4 * 4, 4);
            __builtin_memcpy(&b[i], q.q + 16 + l % 4 * 4, 4);
        }
    }
    __builtin_memcpy(packed + j, a, M / 2);
    __builtin_memcpy(packed + j + M * 4, b, M / 2);
    if (l < M) {
        int r = g * M + (l / (M / 4)) + 4 * (l % (M / 4));
        ds[(id / 32) * M + l] = r < nr ? w[r * nb + k].d : __float2half(0.0f);
    }
}
__global__ void mm_stage(const uint32_t *a, uint32_t *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        b[i] = a[i];
}
static inline int pad(int n) { return (n + 127) / 128 * 128 + 128; }
struct Scratch {
    static constexpr size_t cap = 1024 * 1024;
    uint8_t *hx = nullptr, *gx = nullptr, *mxh = nullptr;
    float *hy = nullptr, *gy = nullptr;
    musaStream_t st = nullptr;
    std::mutex m;
    void init() {
        if (st)
            return;
        CK(musaStreamCreateWithFlags(&st, musaStreamNonBlocking));
        CK(musaHostAlloc((void **)&hx, 2 * cap, musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&mxh, hx, 0));
        CK(musaMalloc((void **)&gx, 2 * cap));
        CK(musaHostAlloc((void **)&hy, 4 * cap, musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&gy, hy, 0));
    }
    void reset() {
        if (st) {
            musaStreamSynchronize(st);
            musaStreamDestroy(st);
            musaFree(gx);
            musaFreeHost(hx);
            musaFreeHost(hy);
            st = nullptr;
        }
    }
    ~Scratch() { reset(); }
};
static Scratch work;

template <int M, int N, int U> void run(Scratch &a, const s4_bridge *w, int t, float *output = nullptr) {
    int nr = w->rows, npad = pad(nr), ng = w->planes;
    auto *p = (const int *)w->device_weights;
    auto *d = (const half *)(p + size_t(N) * npad * ng * 8);
    const auto *act = (const A8 *)a.gx;
    const auto *scales = (const half *)(a.gx + 32 * N * t * ng);
    float *out = output ? output : a.gy;
    // Match the old Q8 split only on the rows originally executed by the GPU.
    int cut = 0;
    if (!getenv("S4_MM_CPU_ORDER")) {
        if (N == 40)
            cut = nr > 4096 ? 11472 : 1440;
        if (N == 128 && ng == 8)
            cut = 320;
        if (N == 256)
            cut = 1952;
        if (N == 160 && nr == 129280)
            cut = nr;
        // Only complete tiles may use the old reduction. The measured
        // splits and the full vocabulary head are multiples of the tile.
        cut = std::min(cut, nr) / M * M;
    }
    if (cut % M != 0)
        std::abort();
    if (cut) {
        constexpr int W = N == 40 ? 16 : 32;
        legacy<M, N, W><<<dim3(cut / M, ng), W * 32, 0, a.st>>>(p, d, act, scales, out, nr, t, npad);
    }
    if (cut < nr) {
        gemv16<M, N, U, 128><<<dim3((nr - cut + 4 * M - 1) / (4 * M), ng), 128, 0, a.st>>>(
            p, d, act, scales, out, nr, t, npad, cut / M);
    }
}
static void forward(const s4_bridge *w, const void *x, float *y, int t) {
    std::lock_guard<std::mutex> guard(work.m);
    work.init();
    const int n = t * w->planes * w->blocks;
    if (t < 1 || t > 6 || n * 34 > 2 * work.cap || w->rows * t * w->planes > work.cap)
        std::abort();
    const auto *a = (const uint8_t *)x;
    for (int i = 0; i < n; i++) {
        memcpy(work.hx + 32 * i, a + i * 34 + 2, 32);
        memcpy(work.hx + n * 32 + 2 * i, a + i * 34, 2);
    }
    int words = (n * 34 + 3) / 4;
    mm_stage<<<(words + 127) / 128, 128, 0, work.st>>>((const uint32_t *)work.mxh, (uint32_t *)work.gx, words);
    int nr = w->rows * w->planes;
    switch (w->blocks) {
    case 40:
        run<16, 40, 4>(work, w, t);
        break;
    case 72:
        run<16, 72, 8>(work, w, t);
        break;
    case 192:
        run<16, 192, 4>(work, w, t);
        break;
    case 160:
        if (nr >= 24576)
            run<32, 160, 4>(work, w, t);
        else
            run<16, 160, 8>(work, w, t);
        break;
    case 128:
        run<16, 128, 8>(work, w, t);
        break;
    case 256:
        run<16, 256, 8>(work, w, t);
        break;
    default:
        std::abort();
    }
    CK(musaGetLastError());
    CK(musaStreamSynchronize(work.st));
    memcpy(y, work.hy, size_t(nr) * t * 4);
}
static void release(s4_bridge *w) {
    if (w) {
        musaFree(w->device_weights);
        delete w;
    }
}
} // namespace s4mm
using s4mm::work;
extern "C" __attribute__((visibility("default"))) s4_bridge *s4_attach_q8(const void *data, int nb, int nr,
                                                                          int ng) {
    if (!data || nr < 1 || nr > 131072 || nb < 1 || nb > 1024 || ng < 1 || ng > 8 ||
        int64_t(nr) * nb * ng > 32 * 1024 * 1024 || int64_t(nr) * ng * 6 > 1024 * 1024)
        return nullptr;
    if (nb != 40 && nb != 72 && nb != 128 && nb != 160 && nb != 192 && nb != 256)
        return nullptr;
    int npad = s4mm::pad(nr);
    size_t items = size_t(nb) * npad * ng;
    void *dev = nullptr;
    if (musaMalloc(&dev, items * 34) != musaSuccess) {
        musaGetLastError();
        return nullptr;
    }
    const size_t srcsz = size_t(nb) * nr;
    s4mm::Q *tmp = nullptr;
    if (musaMalloc((void **)&tmp, srcsz * 34) != musaSuccess) {
        musaFree(dev);
        musaGetLastError();
        return nullptr;
    }
    auto *p = (int4 *)dev;
    auto *ds = (half *)(p + items * 2);
    for (int k = 0; k < ng; k++) {
        CK(musaMemcpy(tmp, ((const uint8_t *)data) + k * srcsz * 34, srcsz * 34, musaMemcpyHostToDevice));
        auto *ptr = (int *)(p + 2 * nb * npad * k);
        if (nb == 160 && nr * ng >= 24576)
            s4mm::convert<32><<<(nb * npad + 127) / 128, 128>>>(tmp, ptr, ds + nb * npad * k, nb, nr, npad);
        else
            s4mm::convert<16><<<(2 * nb * npad + 127) / 128, 128>>>(tmp, ptr, ds + nb * npad * k, nb, nr, npad);
        CK(musaGetLastError());
    }
    CK(musaDeviceSynchronize());
    CK(musaFree(tmp));
    return new s4_bridge{S4_BRIDGE_MAGIC, dev, nb, nr, ng, &s4mm::forward, &s4mm::release};
}
