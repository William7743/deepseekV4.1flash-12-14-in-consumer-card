#include "s4-bridge.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
extern "C" s4_bridge *s4_attach_q8(const void *, int, int, int);
struct q8 {
    uint16_t d;
    int8_t q[32];
};
static_assert(sizeof(q8) == 34);
int main() {
    for (auto shape : {std::vector<int>{1280, 32768, 1},
                       {8192, 5120, 1},
                       {5120, 2304, 1},
                       {2304, 5120, 1},
                       {4096, 1024, 8},
                       {5120, 129280, 1}}) {
        int blocks = shape[0] / 32, nr = shape[1], g = shape[2];
        std::vector<q8> w(blocks * nr * g), x(6 * g * blocks);
        uint32_t seed = 54879;
        auto fill = [&](q8 &b) {
            auto r = [&]() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                return seed;
            };
            b.d = _cvtss_sh(float(1 + r() % 100) * .0001f, 0);
            for (auto &k : b.q)
                k = int(r() % 255) - 127;
        };
        for (auto &v : w)
            fill(v);
        for (auto &v : x)
            fill(v);
        auto *a = s4_attach_q8(w.data(), blocks, nr, g);
        if (!a || a->magic != S4_BRIDGE_MAGIC)
            return 1;
        for (int m = 1; m <= 6; m++) {
            std::vector<float> y(m * nr * g);
            auto run = [&]() { a->forward(a, x.data(), y.data(), m); };
            run();
            double best = 1e15;
            for (int t = 0; t < 2; t++) {
                auto time = std::chrono::steady_clock::now();
                for (int i = 0; i < 8; i++)
                    run();
                best = std::min(
                    best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - time)
                                  .count() /
                              8);
            }
            double se = 0, norm = 0;
            for (int z = 0; z < g; z++)
                for (int t = 0; t < m; t++)
                    for (int row = 0; row < nr; row += 17) {
                        double r = 0;
                        for (int b = 0; b < blocks; b++) {
                            auto &l = w[(z * nr + row) * blocks + b], &u = x[(z * m + t) * blocks + b];
                            int s = 0;
                            for (int j = 0; j < 32; j++)
                                s += l.q[j] * u.q[j];
                            r += double(s) * _cvtsh_ss(l.d) * _cvtsh_ss(u.d);
                        }
                        double e = r - y[(z * m + t) * nr + row];
                        se += e * e;
                        norm += r * r;
                    }
            double err = sqrt(se / norm);
            printf("D=%d N=%d G=%d T=%d %.1fus %.2fGB/s err=%.9g\n", 32 * blocks, nr, g, m, best,
                   w.size() * 34 / best / 1000, err);
            fflush(stdout);
            if (!(err < 0.00001))
                return 2;
        }
        a->release(a);
    }
    puts("PASS");
}
