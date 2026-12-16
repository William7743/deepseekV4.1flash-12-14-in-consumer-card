#include "ggml.h"
#include "ggml-cpu.h"
#include "s4-many.h"
#include <stdio.h>
#include <time.h>
#include <math.h>
static uint32_t seed = 11951;
static uint32_t rng() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static double now() {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC, &s);
    return s.tv_sec + s.tv_nsec * 1e-9;
}
static int test(int nb, int steps) {
    const int n = nb == 20 ? 2304 : 5120, stride = nb * 84;
    unsigned char *w = malloc(3870720 + 64), *x = malloc(nb * 292 * 6 + 64);
    float *base = malloc(24 * n), *got = malloc(24 * n);
    const struct ggml_type_traits_cpu *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
    if (!traits || !traits->vec_dot || traits->vec_dot_type != GGML_TYPE_Q8_K)
        return 3;
    for (int b = 0; b < nb * n; b++) {
        unsigned char *p = w + 84 * b;
        for (int k = 0; k < 80; k++)
            p[k] = rng();
        for (int h = 0; h < 2; h++) {
            uint16_t f = _cvtss_sh((1 + rng() % 113) * 0.00022f, 0);
            memcpy(p + 80 + 2 * h, &f, 2);
        }
    }
    for (int b = 0; b < nb * 6; b++) {
        unsigned char *p = x + b * 292;
        float f = (rng() % 2 ? 1 : -1) * (rng() % 255 + 1) * 0.000085f;
        memcpy(p, &f, 4);
        for (int k = 0; k < 16; k++) {
            int16_t sum = 0;
            for (int t = 0; t < 16; t++) {
                int8_t v = (int8_t)rng();
                sum += v;
                p[4 + 16 * k + t] = (uint8_t)v;
            }
            memcpy(p + 260 + 2 * k, &sum, 2);
        }
    }
    int err = 0;
    const unsigned char *a[6];
    float *out[6];
    for (int k = 0; k < 6; k++) {
        a[k] = x + k * nb * 292;
        out[k] = got + k * n;
        for (int r = 0; r < n; r++)
            traits->vec_dot(nb * 256, base + k * n + r, 0, w + stride * r, 0, a[k], 0, 1);
    }
    for (int nt = 2; nt <= 6; nt++) {
        double first = 0;
        for (int m = 0; m <= 1; m++) {
            memset(got, 0, 24 * n);
            double t0 = now();
            for (int step = 0; step < steps; step++) {
                for (int i = 0; i < n; i += 64) {
                    float *dst[6];
                    for (int k = 0; k < nt; k++)
                        dst[k] = out[k] + i;
                    if (m == 0) {
                        for (int k = 0; k < nt; k++)
                            for (int j = 0; j < 64; j++)
                                traits->vec_dot(nb * 256, dst[k] + j, 0, w + stride * (i + j), 0, a[k], 0, 1);
                    } else
                        s4_vnni_many(w + i * stride, a, dst, 64, nb, nt);
                }
                __asm__ volatile("" ::: "memory");
            }
            double us = (now() - t0) * 1e6 / steps;
            int count = 0;
            for (int r = 0; r < n * nt; r++)
                if (got[r] != base[r])
                    count++;
            if (!m)
                first = us;
            else
                printf("D%d T%d mismatch=%d/%d cpu=%.2fus multi=%.2fus speedup=%.3f\n", nb * 256, nt, count,
                       n * nt, first, us, first / us);
            err += count;
        }
    }
    free(w);
    free(x);
    free(base);
    free(got);
    return err != 0;
}
int main(void) {
    ggml_cpu_init();
    int a = test(20, 14);
    int b = test(9, 14);
    return a || b;
}
