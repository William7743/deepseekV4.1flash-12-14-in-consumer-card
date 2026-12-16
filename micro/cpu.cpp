#include <omp.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <algorithm>
int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 14;
    size_t n = 1024ul * 1024 * 1024;
    auto *p = (__m512i *)aligned_alloc(64, n);
    volatile uint32_t chk = 0;
#pragma omp parallel for schedule(static) num_threads(nt)
    for (size_t i = 0; i < n / 64; i++)
        p[i] = _mm512_set1_epi32(i + 7);
    double best = 0;
    for (int rep = 0; rep < 8; rep++) {
        uint32_t sum = 0;
        double t = omp_get_wtime();
#pragma omp parallel num_threads(nt) reduction(+ : sum)
        {
            __m512i a = _mm512_setzero_si512(), b = a, c = a, d = a;
#pragma omp for schedule(static)
            for (size_t i = 0; i < n / 64; i += 4) {
                a = _mm512_add_epi32(p[i], a);
                b = _mm512_add_epi32(p[i + 1], b);
                c = _mm512_add_epi32(p[i + 2], c);
                d = _mm512_add_epi32(p[i + 3], d);
            }
            sum += _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d)));
        }
        double sec = omp_get_wtime() - t;
        best = std::max(best, n / sec / 1e9);
        chk = sum;
    }
    printf("Threads %d best %.2f GB/s checksum %u\n", nt, best, chk);
    free(p);
}
