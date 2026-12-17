#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "s4-many.h"
#include "candidate.h"

static uint32_t state = 0x7431a9u;
static uint32_t rnd(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static void *alloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n)) {
        fprintf(stderr, "allocation failed: %zu bytes\n", n); exit(2);
    }
    return p;
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void fill_weights(unsigned char *w, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, w += 84) {
        for (int j = 0; j < 80; ++j) w[j] = (unsigned char)rnd();
        for (int j = 0; j < 2; ++j) {
            /* Bounded, positive finite normal fp16 scales. */
            uint16_t h = (uint16_t)(0x0800u + rnd() % 0x1400u);
            memcpy(w + 80 + 2*j, &h, 2);
        }
    }
}
static void fill_acts(unsigned char *p, int blocks) {
    for (int b = 0; b < blocks; ++b, p += 292) {
        float d = (rnd() & 1 ? 1.f : -1.f) * (1 + rnd() % 255) * 0.000085f;
        memcpy(p, &d, 4);
        for (int g = 0; g < 16; ++g) {
            int16_t sum = 0;
            for (int j = 0; j < 16; ++j) {
                int8_t x = (int8_t)((int)(rnd() % 255) - 127);
                p[4 + g*16 + j] = (unsigned char)x; sum += x;
            }
            memcpy(p + 260 + 2*g, &sum, 2);
        }
    }
}
static double run(int candidate, const unsigned char *w, size_t mb,
                  const unsigned char *const *acts, float *out, int matrices,
                  int rows, int nb, int active, int rotation) {
    int chunk = nb == 20 ? 64 : 128;
    int chunks = rows / chunk;
    double start = seconds();
#pragma omp parallel for schedule(static)
    for (int job = 0; job < matrices * chunks; ++job) {
        int m = (job / chunks + rotation) % matrices;
        int r = (job % chunks) * chunk;
        float *dst[6];
        for (int k = 0; k < active; ++k)
            dst[k] = out + ((size_t)m * 6 + k) * rows + r;
        const unsigned char *src = w + (size_t)m * mb + (size_t)r * nb * 84;
        if (candidate) e20_candidate(src, acts, dst, chunk, nb, active);
        else s4_vnni_many(src, acts, dst, chunk, nb, active);
    }
    return seconds() - start;
}
static int compare(const float *a, const float *b, int matrices, int rows, int active) {
    size_t errors = 0;
    for (int m = 0; m < matrices; ++m) for (int k = 0; k < active; ++k)
        for (int r = 0; r < rows; ++r) {
            size_t i = ((size_t)m * 6 + k) * rows + r;
            uint32_t x, y;
            memcpy(&x, a+i, 4); memcpy(&y, b+i, 4);
            if (x != y) {
                if (errors < 8)
                    fprintf(stderr, "m=%d position=%d row=%d control=%08x candidate=%08x\n", m, k, r, x, y);
                ++errors;
            }
        }
    if (errors) fprintf(stderr, "bit mismatches: %zu\n", errors);
    return errors != 0;
}
static double median3(double *v) {
    if (v[0] > v[1]) { double t=v[0]; v[0]=v[1]; v[1]=t; }
    if (v[1] > v[2]) { double t=v[1]; v[1]=v[2]; v[2]=t; }
    if (v[0] > v[1]) { double t=v[0]; v[0]=v[1]; v[1]=t; }
    return v[1];
}
static int test(int rows, int nb, int matrices, int offset) {
    size_t mb = (size_t)rows * nb * 84;
    size_t count = (size_t)matrices * 6 * rows;
    unsigned char *raw = alloc64(mb * matrices + 64);
    unsigned char *w = raw + offset;
    unsigned char *x = alloc64((size_t)6 * nb * 292);
    float *a = alloc64(count * sizeof(float)), *b = alloc64(count * sizeof(float));
    const unsigned char *acts[6];
    fill_weights(w, (size_t)matrices * rows * nb);
    for (int k = 0; k < 6; ++k) {
        unsigned char *p = x + (size_t)k * nb * 292;
        fill_acts(p, nb); acts[k] = p;
    }
    int failed = 0;
    for (int active = 1; active <= 6 && !failed; ++active) {
        double control[3], candidate[3];
        for (int rep = 0; rep < 3; ++rep) {
            int rot = (rep * 7) % matrices;
            if (!(rep & 1)) {
                control[rep] = run(0,w,mb,acts,a,matrices,rows,nb,active,rot);
                candidate[rep] = run(1,w,mb,acts,b,matrices,rows,nb,active,rot);
            } else {
                candidate[rep] = run(1,w,mb,acts,b,matrices,rows,nb,active,rot);
                control[rep] = run(0,w,mb,acts,a,matrices,rows,nb,active,rot);
            }
            if (compare(a,b,matrices,rows,active)) { failed=1; break; }
        }
        if (!failed) {
            double c = median3(control), d = median3(candidate);
            printf("rows=%d cols=%d offset=%d active=%d control=%.3f GB/s candidate=%.3f GB/s ratio=%.3f\n",
                   rows, nb*256, offset, active, mb*matrices/c/1e9, mb*matrices/d/1e9, c/d);
            fflush(stdout);
        }
    }
    free(raw); free(x); free(a); free(b);
    return failed;
}
int main(void) {
    int workers = getenv("OMP_NUM_THREADS") ? omp_get_max_threads() : 14;
    omp_set_dynamic(0); omp_set_num_threads(workers);
    int matrices = 32;
    const char *env = getenv("E20_MATRICES");
    if (env) {
        matrices = atoi(env);
        if (matrices < 1 || matrices > 96) {
            fprintf(stderr, "E20_MATRICES must be 1..96\n"); return 2;
        }
    }
    printf("workers=%d matrices=%d; throughput counts weight bytes only\n", workers, matrices);
    int failed = 0;
    for (int offset = 0; offset <= 32; offset += 32) {
        failed |= test(2304,20,matrices,offset);
        failed |= test(5120,9,matrices,offset);
    }
    return failed ? 1 : 0;
}
