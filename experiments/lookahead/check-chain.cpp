#include <stdio.h>
#include <vector>
#include <string.h>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>
#include <stdint.h>
#include <immintrin.h>
#include "s4-hybrid.h"
extern "C" void quantize_row_q8_0(const float *, void *, int64_t);
extern "C" void ggml_cpu_init(void);
struct Q {
    uint16_t d;
    int8_t q[32];
};
static_assert(sizeof(Q) == 34);
static float product(const Q *w, const Q *x, int nb, bool old_gpu) {
    float sums[32] = {};
    const int lanes = old_gpu && !getenv("S4_MM_CPU_ORDER") ? 32 : 1;
    for (int k = 0; k < nb; k++) {
        int z = 0;
        for (int l = 0; l < 32; l++)
            z += int(w[k].q[l]) * int(x[k].q[l]);
        const int lane = k % lanes;
        sums[lane] = std::fma(_cvtsh_ss(w[k].d) * _cvtsh_ss(x[k].d), float(z), sums[lane]);
    }
    for (int stride = lanes / 2; stride; stride /= 2)
        for (int k = 0; k < stride; ++k) sums[k] += sums[k + stride];
    return sums[0];
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ggml_cpu_init();
    int failures = 0;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    auto get = (const s4_ops *(*)())dlsym(h, "s4_get_ops");
    if (!get) return 4;
    auto set=(void(*)(int))dlsym(h,"s4_progress_config");
    if(!set)return 8;
    set(getenv("WIDE_RECORD")?65536:0);
    auto api = get();
    if (!api || api->abi != S4_HYBRID_ABI)
        return 4;
    std::vector<Q> a(128 * 8192), b(256 * 5120), x(128 * 8 * 6), x2(6 * 256);
    std::vector<float> y(6 * 5120), t(8192 * 6), out(6 * 5120);
    uint32_t seed = 7182;
    auto r = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill = [&](Q &v) {
        v.d = _cvtss_sh((r() % 40 + 1) * .0004f, 0);
        for (auto &c : v.q)
            c = int(r() % 255) - 127;
    };
    for (auto &v : a)
        fill(v);
    for (auto &v : b)
        fill(v);
    for (auto &v : x)
        fill(v);
    for (int nt = 1; nt <= 6; nt++) {
        for (int z = 0; z < nt; z++) {
            for (int i = 0; i < 8192; i++)
                t[z * 8192 + i] = product(a.data() + i * 128, x.data() + ((i / 1024) * nt + z) * 128, 128, i % 1024 < 320);
            quantize_row_q8_0(t.data() + 8192 * z, x2.data() + z * 256, 8192);
            for (int j = 0; j < 5120; j++)
                y[z * 5120 + j] = product(b.data() + j * 256, x2.data() + z * 256, 256, j < 1952);
        }
        auto go = [&]() { api->ab(a.data(), b.data(), x.data(), out.data(), nt); };
        go();
        double e = 0, total = 0;
        int nne = 0;
        for (int j = 0; j < 5120 * nt; j++) {
            e += pow(double(y[j]) - out[j], 2);
            total += pow(double(y[j]), 2);
            nne += y[j] != out[j];
        }
        std::vector<double> times;
        for (int step = 0; step < 80; step++) {
            auto start = std::chrono::steady_clock::now();
            go();
            times.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        }
        failures += nne;
        std::sort(times.begin(), times.end());
        printf("AB T%d p50 %.2fus p95 %.2fus rel %g mismatch %d/%d\n", nt, times[40], times[75],
               sqrt(e / total), nne, nt * 5120);
        fflush(stdout);
    }
    ((void (*)())dlsym(h, "s4_release_model"))();
    dlclose(h);
    return failures ? 5 : 0;
}
