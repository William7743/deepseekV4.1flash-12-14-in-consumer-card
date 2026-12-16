#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline float s4_reduce_8(__m256 v) {
    __m128 v4 = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    return _mm_cvtss_f32(_mm_add_ss(v2, _mm_movehdup_ps(v2)));
}
static inline __attribute__((always_inline)) __m512i s4_scales(__m512i vec, int h) {
    const __m512i index = _mm512_set_epi64(0x8009800980098009LL, 0x8009800980098009LL, 0x8008800880088008LL,
                                           0x8008800880088008LL, 0x8001800180018001LL, 0x8001800180018001LL,
                                           0x8000800080008000LL, 0x8000800080008000LL);
    return _mm512_shuffle_epi8(vec, _mm512_add_epi16(index, _mm512_set1_epi16(h * 2)));
}
// One block keeps the original 8 FP32 FMA chains. Merge the two 128-element
// halves in integer space so no FP operations are rearranged.

static inline __attribute__((always_inline)) void s4_vnni_multi(const unsigned char *base,
                                                                const unsigned char *const *act,
                                                                float *const *out, int n, int nb, int active) {
    const int rowbytes = nb * 84;
    for (int i = 0; i < n; i++) {
        __m256 acc[6];
#pragma GCC unroll 6
        for (int k = 0; k < active; k++)
            acc[k] = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const unsigned char *q = base + rowbytes * i + 84 * b;
            const __m128i both = _mm_loadu_si128((const __m128i *)q);
            const __m128i lower = _mm_set1_epi8(15);
            const __m512i sc = _mm512_broadcast_i32x4(_mm_and_si128(both, lower));
            const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(both, 4), lower));
            const __m512i bits = _mm512_loadu_si512(q + 16);
            __m512i z[4], scs[4];
#pragma GCC unroll 4
            for (int h = 0; h < 4; h++) {
                z[h] = _mm512_and_si512(_mm512_srli_epi16(bits, 2 * h), _mm512_set1_epi8(3));
                scs[h] = s4_scales(sc, h);
            }
            uint16_t scale[2];
            memcpy(scale, q + 80, 4);
            const float d = _cvtsh_ss(scale[0]), dm = _cvtsh_ss(scale[1]);
#pragma GCC unroll 6
            for (int k = 0; k < active; k++) {
                const unsigned char *p = act[k] + 292 * b;
                float dx;
                memcpy(&dx, p, 4);
                const __m256i neg = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(p + 260)), mins);
                __m512i sum = _mm512_setzero_si512();
#pragma GCC unroll 4
                for (int h = 0; h < 4; h++) {
                    __m256i lo = _mm256_loadu_si256((const __m256i *)(p + 4 + h * 32));
                    __m256i hi = _mm256_loadu_si256((const __m256i *)(p + 132 + h * 32));
                    __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    sum = _mm512_dpwssd_epi32(sum, scs[h], _mm512_maddubs_epi16(z[h], x));
                }
                const __m256i dot =
                    _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
                acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(-dm * dx), _mm256_cvtepi32_ps(neg), acc[k]);
                acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * dx), _mm256_cvtepi32_ps(dot), acc[k]);
            }
        }
#pragma GCC unroll 6
        for (int k = 0; k < active; k++)
            out[k][i] = s4_reduce_8(acc[k]);
    }
}
// The paired 256-bit dot chains share decoded weights but keep a different
// accumulator for every token mapped to this expert.
static void s4_vnni_many(const void *weights, const unsigned char *const *acts, float *const *out, int rows,
                         int blocks, int active) {
    switch (active) {
    case 2:
        s4_vnni_multi((const unsigned char *)weights, acts, out, rows, blocks, 2);
        break;
    case 3:
        s4_vnni_multi((const unsigned char *)weights, acts, out, rows, blocks, 3);
        break;
    case 4:
        s4_vnni_multi((const unsigned char *)weights, acts, out, rows, blocks, 4);
        break;
    case 5:
        s4_vnni_multi((const unsigned char *)weights, acts, out, rows, blocks, 5);
        break;
    case 6:
        s4_vnni_multi((const unsigned char *)weights, acts, out, rows, blocks, 6);
        break;
    default:
        abort();
    }
}
#endif
