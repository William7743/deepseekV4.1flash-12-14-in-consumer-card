#include "../bridge/s4-bridge.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <immintrin.h>
#include <vector>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <algorithm>
#include <cstring>
using make_fn = s4_bridge *(*)(const void *, int, int, int);
struct Q {
    uint16_t d;
    int8_t q[32];
};
float cpu(const Q *w, const Q *x, int nb) {
    float v = 0;
    for (int k = 0; k < nb; k++) {
        int s = 0;
        for (int j = 0; j < 32; j++)
            s += int(w[k].q[j]) * int(x[k].q[j]);
        v = std::fma(_cvtsh_ss(w[k].d) * _cvtsh_ss(x[k].d), float(s), v);
    }
    return v;
}
int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    void *a = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void *b = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!a || !b) {
        printf("%s\n", dlerror());
        return 2;
    }
    make_fn old = (make_fn)dlsym(a, "s4_attach_q8"), fresh = (make_fn)dlsym(b, "s4_attach_q8");
    if (!old || !fresh) return 3;
    uint32_t seed = 1234;
    auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill = [&](Q &v) {
        v.d = _cvtss_sh((random() % 33 + 1) * .0008f, 0);
        for (auto &q : v.q)
            q = random() % 255 - 127;
    };
    int failed = 0;
    for (auto spec : {std::vector<int>{40, 19664, 1, 11472},
                      {40, 2464, 1, 1440},
                      {256, 5120, 1, 1952},
                      {128, 1024, 8, 320},
                      {160, 129280, 1, 129280}}) {
        int nb = spec[0], nr = spec[1], ng = spec[2], cut = spec[3];
        std::vector<Q> w(nb * nr * ng), x(nb * ng * 6);
        for (auto &r : w)
            fill(r);
        for (auto &r : x)
            fill(r);
        auto *o = old(w.data(), nb, nr, ng), *n = fresh(w.data(), nb, nr, ng);
        if (!o || !n)
            return 3;
        for (int t : {1, 2, 3, 4, 6}) {
            std::vector<float> u(t * nr * ng), v(t * nr * ng);
            o->forward(o, x.data(), u.data(), t);
            for (int z = 0; z < ng; z++)
                for (int j = 0; j < t; j++)
                    for (int r = cut; r < nr; r++)
                        u[(z * t + j) * nr + r] =
                            cpu(w.data() + (z * nr + r) * nb, x.data() + (z * t + j) * nb, nb);
            n->forward(n, x.data(), v.data(), t);
            int e = 0;
            double err = 0, den = 0;
            for (int i = 0; i < (int)u.size(); i++) {
                if (u[i] != v[i])
                    e++;
                err += pow(double(u[i]) - v[i], 2);
                den += pow(u[i], 2);
            }
            failed += e;
            double best = 1e9;
            for (int i = 0; i < 12; i++) {
                auto start = std::chrono::steady_clock::now();
                n->forward(n, x.data(), v.data(), t);
                best = std::min(
                    best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                              .count());
            }
            printf("D%d N%d G%d T%d cut=%d mismatch=%d/%zu rel=%g best=%.2f\n", nb * 32, nr, ng, t, cut, e,
                   u.size(), sqrt(err / den), best);
            fflush(stdout);
        }
        o->release(o);
        n->release(n);
    }
    return failed > 0;
}
