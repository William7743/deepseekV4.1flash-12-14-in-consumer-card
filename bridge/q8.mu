#include <musa_runtime.h>
#include <musa_fp16.h>
#include <vector>
#include <cstdint>
#include <cstdio>
#include "s4-bridge.h"
#include <mutex>
#include <memory>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#define CK(r)                                                                                                \
    do {                                                                                                     \
        auto err = (r);                                                                                      \
        if (err != musaSuccess) {                                                                            \
            printf("error %d %s\n", __LINE__, musaGetErrorString(err));                                      \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
__device__ __forceinline__ int dot(int4 a, int4 b) {
    return __dp4a(a.x, b.x, __dp4a(a.y, b.y, __dp4a(a.z, b.z, __dp4a(a.w, b.w, 0))));
}
template <int W, int B, int T>
__global__ void packed8(const int4 *__restrict__ w, const half *__restrict__ d, const int4 *__restrict__ x,
                        const half *__restrict__ dx, float *__restrict__ out, int nb, int nr, int groups) {
    const int row = blockIdx.x * (B / W) + threadIdx.x / W;
    const int lane = threadIdx.x % W;
    if (row >= nr)
        return;
    float s[T] = {};
    for (int i = lane; i < nb; i += W) {
        const int off = (blockIdx.y * nr + row) * nb + i;
        const int4 w0 = w[off], w1 = w[off + nb * nr * groups];
        const float scale = __half2float(d[off]);
#pragma unroll
        for (int t = 0; t < T; t++) {
            int j = (blockIdx.y * T + t) * nb + i;
            const int v = dot(w0, x[j]) + dot(w1, x[nb * T * groups + j]);
            s[t] += v * (scale * __half2float(dx[j]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float v = s[t];
#pragma unroll
        for (int j = W / 2; j > 0; j >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, j, W);
        if (lane == 0)
            out[row + nr * (t + blockIdx.y * T)] = v;
    }
}

__global__ void stage_x(const uint32_t *input, uint32_t *output, int count) {
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l < count)
        output[l] = input[l];
}
namespace {
struct scratch {
    static constexpr int mx = 1024 * 1024;
    uint8_t *hx = nullptr, *gx = nullptr, *mxh = nullptr;
    float *hy = nullptr, *gy = nullptr;
    musaStream_t st = nullptr;
    std::mutex m;
    void init() {
        if (st)
            return;
        CK(musaStreamCreateWithFlags(&st, musaStreamNonBlocking));
        CK(musaHostAlloc((void **)&hx, 2 * mx, musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&mxh, hx, 0));
        CK(musaMalloc((void **)&gx, 2 * mx));
        CK(musaHostAlloc((void **)&hy, 4 * mx, musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&gy, hy, 0));
    }
    void reset() {
        if (st) {
            musaStreamDestroy(st);
            musaFree(gx);
            musaFreeHost(hx);
            musaFreeHost(hy);
            st = nullptr;
        }
    }
    ~scratch() { reset(); }
};
scratch work;
void pack(uint8_t *dest, const uint8_t *src, size_t nb) {
    for (size_t b = 0; b < nb; b++) {
        const auto *s = src + b * 34;
        memcpy(dest + (b + nb * 0) * 16, s + 2, 16);
        memcpy(dest + (b + nb) * 16, s + 18, 16);
        memcpy(dest + nb * 32 + b * 2, s, 2);
    }
}
void release(s4_bridge *w) {
    if (w) {
        musaFree(w->device_weights);
        delete w;
    }
}
template <int T> void mv(scratch &a, const s4_bridge *w) {
    const int nb = w->blocks, nr = w->rows, g = w->planes;
    const int4 *A = (const int4 *)w->device_weights, *X = (const int4 *)a.gx;
    const half *d = (const half *)(A + 2 * nb * nr * g), *dx = (const half *)(X + 2 * T * nb * g);
    if (nb <= 48) {
        packed8<16, 128, T><<<dim3((nr + 7) / 8, g), 128, 0, a.st>>>(A, d, X, dx, a.gy, nb, nr, g);
    } else {
        packed8<32, 128, T><<<dim3((nr + 3) / 4, g), 128, 0, a.st>>>(A, d, X, dx, a.gy, nb, nr, g);
    }
}
void forward(const s4_bridge *w, const void *x, float *y, int t) {
    std::lock_guard<std::mutex> guard(work.m);
    work.init();
    const int count = t * w->planes * w->blocks;
    if (count * 34 > work.mx * 2 || w->rows * t * w->planes > work.mx)
        std::abort();
    pack(work.hx, (const uint8_t *)x, count);
    const int words = (34 * count + 3) / 4;
    stage_x<<<(words + 127) / 128, 128, 0, work.st>>>((const uint32_t *)work.mxh, (uint32_t *)work.gx, words);
    switch (t) {
    case 1:
        mv<1>(work, w);
        break;
    case 2:
        mv<2>(work, w);
        break;
    case 3:
        mv<3>(work, w);
        break;
    case 4:
        mv<4>(work, w);
        break;
    case 5:
        mv<5>(work, w);
        break;
    case 6:
        mv<6>(work, w);
        break;
    default:
        std::abort();
    }
    CK(musaGetLastError());
    const size_t len = w->rows * t * w->planes * sizeof(float);

    CK(musaStreamSynchronize(work.st));
    memcpy(y, work.hy, len);
}
} // namespace
extern "C" __attribute__((visibility("default"))) s4_bridge *s4_attach_q8(const void *weights, int blocks,
                                                                          int rows, int planes) {
    if (blocks <= 0 || rows <= 0 || planes <= 0 || blocks > 1024 || rows > 131072 || planes > 8 ||
        (int64_t)blocks * rows * planes > 32 * 1024 * 1024 || int64_t(rows) * planes * 6 > work.mx)
        return nullptr;
    const size_t elements = (size_t)blocks * rows * planes;
    const size_t bytes = elements * 34;
    std::unique_ptr<uint8_t[]> host(new uint8_t[bytes]);
    pack(host.get(), (const uint8_t *)weights, elements);
    void *dev = nullptr;
    if (musaMalloc(&dev, bytes) != musaSuccess) {
        musaGetLastError();
        return nullptr;
    }
    if (musaMemcpy(dev, host.get(), bytes, musaMemcpyHostToDevice) != musaSuccess) {
        musaFree(dev);
        musaGetLastError();
        return nullptr;
    }
    return new s4_bridge{S4_BRIDGE_MAGIC, dev, blocks, rows, planes, &forward, &release};
}
