#pragma once
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <vector>
#include <chrono>
#include <utility>
#define CK(x)                                                                                                \
    do {                                                                                                     \
        auto e = (x);                                                                                        \
        if (e != musaSuccess) {                                                                              \
            fprintf(stderr, "error %d %s\n", __LINE__, musaGetErrorString(e));                               \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (0)
struct Q2 {
    uint8_t sc[16];
    uint8_t q[64];
    half d, dm;
};
struct A {
    float d;
    int8_t q[256];
    int16_t sums[16];
};
static_assert(sizeof(Q2) == 84 && sizeof(A) == 292);
constexpr int nPer = 2304 * 5120 / 64;
struct Route {
    int slot, x;
};
struct Batch {
    Route r[36];
};
template <int T> __global__ void stage_raw(const uint32_t *in, uint32_t *out, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len)
        out[i] = in[i];
}
template <int nb>
__global__ void exact2(const Q2 *__restrict__ q, const A *__restrict__ x, float *y, Batch b) {
    constexpr int nr = nPer / 4 / nb;
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    if (row >= nr)
        return;
    const Route key = b.r[blockIdx.y];
    const Q2 *W = q + (uint64_t(key.slot) * nr + row) * nb;
    const A *X = x + key.x * nb;
    float v = 0;
#pragma unroll 2
    for (int k = 0; k < nb; ++k) {
        const Q2 &w = W[k];
        const A &a = X[k];
        const int l0 = lane >> 2;
        int q0, q1;
        __builtin_memcpy(&q0, w.q + lane * 4, 4);
        __builtin_memcpy(&q1, w.q + lane * 4 + 32, 4);
        int prod = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            int x0, x1;
            __builtin_memcpy(&x0, a.q + lane * 4 + 32 * h, 4);
            __builtin_memcpy(&x1, a.q + lane * 4 + 128 + 32 * h, 4);
            const int sc0 = w.sc[l0 + 2 * h] & 15;
            const int sc1 = w.sc[l0 + 8 + 2 * h] & 15;
            prod += __dp4a((q0 >> (2 * h)) & 0x03030303, x0, 0) * sc0 +
                    __dp4a((q1 >> (2 * h)) & 0x03030303, x1, 0) * sc1;
        }
        const int neg =
            (w.sc[2 * lane] >> 4) * a.sums[2 * lane] + (w.sc[2 * lane + 1] >> 4) * a.sums[2 * lane + 1];
        const float d = a.d * __half2float(w.d), md = -a.d * __half2float(w.dm);
        v = fmaf(md, float(neg), v);
        v = fmaf(d, float(prod), v);
    }
#pragma unroll
    for (int m = 4; m; m >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, m, 8);
    if (!lane)
        y[blockIdx.y * nr + row] = v;
}
