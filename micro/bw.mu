#include <musa_runtime.h>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        musaError_t e = (x);                                                                                 \
        if (e != musaSuccess) {                                                                              \
            printf("line=%d %s\n", __LINE__, musaGetErrorString(e));                                        \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
__global__ void readbw(const float4 *a, float *sink, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        float4 v = a[i];
        v0 += v.x;
        v1 += v.y;
        v2 += v.z;
        v3 += v.w;
    }
    sink[tid] = v0 + v1 + v2 + v3;
}
__global__ void vcopy(const float4 *a, float4 *b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x)
        b[i] = a[i];
}
__global__ void noop(float *b) {
    if (threadIdx.x == 0)
        b[blockIdx.x] = 1.f;
}
int main() {
    musaDeviceProp p;
    CHECK(musaGetDeviceProperties(&p, 0));
    printf("%s MPs=%d warp=%d bus=%d clock=%d total=%ld\n", p.name, p.multiProcessorCount, p.warpSize,
           p.memoryBusWidth, p.memoryClockRate, (long)p.totalGlobalMem);
    size_t B = 1ul << 30;
    float4 *a, *b;
    float *host;
    CHECK(musaMalloc((void **)&a, B));
    CHECK(musaMalloc((void **)&b, B));
    CHECK(musaMallocHost((void **)&host, B / 4));
    CHECK(musaMemset(a, 1, B));
    CHECK(musaMemset(b, 0, B));
    std::fill(host, host + B / 16, 1.0f);
    CHECK(musaDeviceSynchronize());
    int n = B / sizeof(float4);
    auto run = [&](const char *label, int reps, size_t bytes, auto launch) {
        launch();
        CHECK(musaDeviceSynchronize());
        double best = 1e9;
        for (int it = 0; it < 3; it++) {
            auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; i++)
                launch();
            CHECK(musaDeviceSynchronize());
            double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() /
                reps;
            best = std::min(best, us);
        }
        printf("%s %.2fus %.2f GB/s\n", label, best, bytes / best / 1000);
        fflush(stdout);
    };
    run("launch", 512, 0, [&]() { noop<<<32, 32>>>((float *)b); });
    for (int blocks : {256, 1024, 4096, 16384}) {
        printf("blocks=%d ", blocks);
        run("read", 16, B, [&]() { readbw<<<blocks, 256>>>(a, (float *)b, n); });
        run("copy", 8, 2 * B, [&]() { vcopy<<<blocks, 256>>>(a, b, n); });
    }
    run("h2d", 10, B / 4, [&]() { CHECK(musaMemcpyAsync(a, host, B / 4, musaMemcpyHostToDevice)); });
    run("d2h", 10, B / 4, [&]() { CHECK(musaMemcpyAsync(host, a, B / 4, musaMemcpyDeviceToHost)); });
    CHECK(musaFreeHost(host));
    CHECK(musaFree(b));
    CHECK(musaFree(a));
}
