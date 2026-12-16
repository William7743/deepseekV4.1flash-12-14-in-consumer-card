#pragma once
#include "../hybrid/q2.cuh"
#include <mma.h>
namespace s4q {
using namespace mtmusa::wmma;
struct PageIds {
    int v[64];
};
// Reorder a tile into the exact A fragments expected by mp_22. Each
// 16-row tile keeps 16 * 84 bytes. The min terms are paired by CPU lane.
struct alignas(16) Tile16 {
    int2 q[4][32];
    uint16_t sc[4][8][2];
    int mn[32];
    half d[4][4], dm[4][4];
};
static_assert(sizeof(Tile16) == 16 * 84);
__global__ void transform_small(const Q2 *src, Tile16 *dst, int nb, int nr, PageIds pages) {
    src += uint64_t(blockIdx.y) * (nPer / 4);
    dst += uint64_t(pages.v[blockIdx.y]) * (nPer / 64);
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 2 * nr * nb)
        return;
    int l = id % 32, g = id / 32 / nb, k = (id / 32) % nb;
    const int base = g * 16 * nb + k;
    Tile16 &w = dst[id / 32];
#pragma unroll
    for (int h = 0; h < 4; h++) {
        int q[2];
        uint16_t sc[2] = {};
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const Q2 &a = src[base + (l / 4 + 8 * r) * nb];
            __builtin_memcpy(&q[r], a.q + 16 * h + 4 * (l % 4), 4);
#pragma unroll
            for (int b = 0; b < 4; b++) {
                int i = 8 * (h / 2) + (h & 1) + b * 2;
                sc[r] |= uint16_t(a.sc[i] & 15) << (4 * b);
            }
        }
        __builtin_memcpy(&w.q[h][l], q, 8);
        if ((l % 4) == 0)
            __builtin_memcpy(&w.sc[h][l / 4][0], sc, 4);
    }
    const int row = l / 8, lane = l % 8;
    uint8_t mn[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const Q2 &a = src[base + (row + j * 4) * nb];
        mn[j] = (a.sc[lane * 2] >> 4) | (a.sc[lane * 2 + 1] & 240);
    }
    __builtin_memcpy(&w.mn[l], mn, 4);
    if (lane >= 4)
        return;
    const Q2 &a = src[base + (row + lane * 4) * nb];
    w.d[row][lane] = a.d;
    w.dm[row][lane] = a.dm;
}
// Preserve the original eight partial sums. B contributes only its
// corresponding four-byte activation group to each column. Scaling the
// unpacked bytes cannot carry since 3 * 15 = 45.
template <int nb, int B>
__global__ void tensor16(const Tile16 *__restrict__ q, const A *__restrict__ x, float *y, Batch b) {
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
        if (!lane)
            y[blockIdx.y * nr + tile * 16 + row + 4 * j] = v[j];
    }
}

} // namespace s4q
