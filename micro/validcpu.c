#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
typedef struct {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;
#define GGML_CPU_FP16_TO_FP32(d) _cvtsh_ss(d)
static void s4_matvec16(const uint8_t *w, const block_q8_0 *act, float *out, int blocks, int ngroups) {
    float scales[1024];
    int corr[1024];
    for (int i = 0; i < blocks; i++) {
        __m256i a = _mm256_loadu_si256((const __m256i *)act[i].qs);
        __m256i t = _mm256_sad_epu8(_mm256_xor_si256(a, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
        __m128i v = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        int sx = _mm_cvtsi128_si32(v) + _mm_extract_epi32(v, 2) - 4096;
        corr[i] = -128 * sx;
        scales[i] = GGML_CPU_FP16_TO_FP32(act[i].d);
    }
    for (int g = 0; g < ngroups; g++) {
        __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < blocks; i++, w += 576) {
            __m512i v = _mm512_set1_epi32(corr[i]);
            __m512i v1 = _mm512_setzero_si512();
            for (int j = 0; j < 8; j += 2) {
                int32_t u0, u1;
                memcpy(&u0, act[i].qs + 4 * j, 4);
                memcpy(&u1, act[i].qs + 4 * j + 4, 4);
                v = _mm512_dpbusd_epi32(v, _mm512_load_si512(w + (j + 1) * 64), _mm512_set1_epi32(u0));
                v1 = _mm512_dpbusd_epi32(v1, _mm512_load_si512(w + (j + 2) * 64), _mm512_set1_epi32(u1));
            }
            __m512 scale = _mm512_mul_ps(_mm512_load_ps(w), _mm512_set1_ps(scales[i]));
            sum = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(_mm512_add_epi32(v, v1)), sum);
        }
        _mm512_storeu_ps(out + 16 * g, sum);
    }
}
// Multiple draft verification rows share the same Q8 weights.
static inline __attribute__((always_inline)) void s4_multi16(const uint8_t *w, const block_q8_0 *act,
                                                             float *out, int blocks, int ngroups, int nr,
                                                             size_t stride) {
    int32_t corr[6][256];
    float scales[6][256];
    for (int b = 0; b < nr; b++)
        for (int i = 0; i < blocks; i++) {
            const block_q8_0 *x = act + b * blocks + i;
            const __m256i a = _mm256_loadu_si256((const __m256i *)x->qs);
            const __m256i t =
                _mm256_sad_epu8(_mm256_xor_si256(a, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
            const __m128i v = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            corr[b][i] = -128 * (_mm_cvtsi128_si32(v) + _mm_extract_epi32(v, 2) - 4096);
            scales[b][i] = GGML_CPU_FP16_TO_FP32(x->d);
        }
    for (int g = 0; g < ngroups; g++) {
        __m512 sum[6];
        for (int b = 0; b < nr; b++)
            sum[b] = _mm512_setzero_ps();
        for (int i = 0; i < blocks; i++, w += 576) {
            __m512i v[6];
            for (int b = 0; b < nr; b++)
                v[b] = _mm512_set1_epi32(corr[b][i]);
            for (int j = 0; j < 8; j++) {
                __m512i u = _mm512_load_si512(w + 64 + j * 64);
                for (int b = 0; b < nr; b++) {
                    int32_t q;
                    memcpy(&q, act[b * blocks + i].qs + 4 * j, 4);
                    v[b] = _mm512_dpbusd_epi32(v[b], u, _mm512_set1_epi32(q));
                }
            }
            __m512 ws = _mm512_load_ps(w);
            for (int b = 0; b < nr; b++)
                sum[b] = _mm512_fmadd_ps(_mm512_mul_ps(ws, _mm512_set1_ps(scales[b][i])),
                                         _mm512_cvtepi32_ps(v[b]), sum[b]);
        }
        for (int b = 0; b < nr; b++)
            _mm512_storeu_ps(out + 16 * g + b * stride, sum[b]);
    }
}

int main(void) {
    for (int blocks = 40; blocks <= 256; blocks = blocks == 40    ? 72
                                                  : blocks == 72  ? 128
                                                  : blocks == 128 ? 160
                                                  : blocks == 160 ? 256
                                                                  : 257) {
        const int nt = 6, nr = 128, groups = nr / 16;
        block_q8_0 *a = malloc(sizeof(block_q8_0) * nt * blocks);
        block_q8_0 *b = malloc(sizeof(block_q8_0) * nr * blocks);
        uint8_t *base = aligned_alloc(64, 576 * groups * blocks);
        float *out = malloc(nr * nt * 4);
        for (int i = 0; i < (nr + nt) * blocks; i++) {
            block_q8_0 *q = i < nt * blocks ? a + i : b + (i - nt * blocks);
            q->d = _cvtss_sh((1 + rand() % 100) * 0.00005f, 0);
            for (int j = 0; j < 32; j++)
                q->qs[j] = (int)(rand() % 255) - 127;
        }
        for (int g = 0; g < groups; g++)
            for (int i = 0; i < blocks; i++) {
                uint8_t *y = base + 576 * (g * blocks + i);
                for (int row = 0; row < 16; row++) {
                    const block_q8_0 *v = b + blocks * (g * 16 + row) + i;
                    ((float *)y)[row] = GGML_CPU_FP16_TO_FP32(v->d);
                    for (int z = 0; z < 8; z++) {
                        uint32_t q;
                        memcpy(&q, v->qs + 4 * z, 4);
                        ((uint32_t *)(y + 64))[z * 16 + row] = q ^ 0x80808080U;
                    }
                }
            }
        for (int m = 1; m <= nt; m++) {
            if (m == 1)
                s4_matvec16(base, a, out, blocks, groups);
            else
                s4_multi16(base, a, out, blocks, groups, m, nr);
            double se = 0, norm = 0;
            for (int j = 0; j < m; j++)
                for (int row = 0; row < nr; row++) {
                    double ref = 0;
                    for (int i = 0; i < blocks; i++) {
                        const block_q8_0 *x = a + j * blocks + i;
                        const block_q8_0 *y = b + row * blocks + i;
                        int sm = 0;
                        for (int k = 0; k < 32; k++)
                            sm += (int)x->qs[k] * y->qs[k];
                        ref += sm * (double)_cvtsh_ss(x->d) * _cvtsh_ss(y->d);
                    }
                    double diff = ref - out[nr * j + row];
                    se += diff * diff;
                    norm += ref * ref;
                }
            double error = sqrt(se / norm);
            if (!(error < 1e-5))
                return 2;
            printf("width=%d T=%d relative_error=%.9g\n", 32 * blocks, m, error);
        }
        free(out);
        free(base);
        free(a);
        free(b);
    }
    puts("PASS");
    return 0;
}
