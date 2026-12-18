#pragma once
// Across two disjoint groups of 16 rows, broadcast each activation once.
// No weight repack. Every output uses its original block and FMA order.
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
struct pc_inputs {
    int32_t words[8], correction;
    float scale;
};
static inline __attribute__((always_inline)) void
pc_dense(const uint8_t *w, const block_q8_0 *act, float *out,
         int blocks, int groups, int n, size_t stride, int pair) {
    struct pc_inputs side[40][6];
    if(blocks!=40 || groups<2 || n<1 || n>6) {
        s4_multi16(w,act,out,blocks,groups,n,stride);return;
    }
    for(int i=0;i<40;i++)for(int c=0;c<n;c++){
        const block_q8_0 *x=act+c*40+i;
        const __m256i a=_mm256_loadu_si256((const __m256i*)x->qs);
        const __m256i t=_mm256_sad_epu8(_mm256_xor_si256(a,_mm256_set1_epi8(-128)),_mm256_setzero_si256());
        const __m128i v=_mm_add_epi64(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
        struct pc_inputs *s=&side[i][c];
        s->correction=-128*(_mm_cvtsi128_si32(v)+_mm_extract_epi32(v,2)-4096);
        s->scale=GGML_CPU_FP16_TO_FP32(x->d);
        memcpy(s->words,x->qs,32);
    }
    const size_t pitch=40*576;
    int g=0;
    const int span=groups/pair;
    for(;g<span;g++){
        __m512 acc[3][6];
        for(int t=0;t<pair;t++)for(int c=0;c<n;c++)acc[t][c]=_mm512_setzero_ps();
#pragma GCC unroll 1
        for(int i=0;i<40;i++){
            const struct pc_inputs *s=side[i];
            const uint8_t *p=w+pitch*g+i*576;
            __m512i v[3][6];
#pragma GCC unroll 6
            for(int c=0;c<n;c++){
                const __m512i bias=_mm512_set1_epi32(s[c].correction);
                for(int t=0;t<pair;t++)v[t][c]=bias;
            }
#pragma GCC unroll 8
            for(int j=0;j<8;j++){
                __m512i u[3];
                for(int t=0;t<pair;t++)u[t]=_mm512_load_si512(p+t*span*pitch+64+j*64);
#pragma GCC unroll 6
                for(int c=0;c<n;c++){
                    const int32_t raw=s[c].words[j];
                    const __m512i x=_mm512_set1_epi32(raw);
                    for(int t=0;t<pair;t++)v[t][c]=_mm512_dpbusd_epi32(v[t][c],u[t],x);
                }
            }
#pragma GCC unroll 3
            for(int t=0;t<pair;t++){
                const __m512 scale=_mm512_load_ps(p+t*span*pitch);
#pragma GCC unroll 6
                for(int c=0;c<n;c++){
                    const __m512 mul=_mm512_mul_ps(scale,_mm512_set1_ps(s[c].scale));
                    acc[t][c]=_mm512_fmadd_ps(mul,_mm512_cvtepi32_ps(v[t][c]),acc[t][c]);
                }
            }
        }
        for(int t=0;t<pair;t++)for(int c=0;c<n;c++)
            _mm512_storeu_ps(out+16*(g+t*span)+stride*c,acc[t][c]);
    }
    g*=pair;
    if(g<groups)s4_multi16(w+g*pitch,act,out+16*g,blocks,groups-g,n,stride);
}
static void pc_dense_run(const uint8_t *w, const block_q8_0 *act, float *dst,
                        int blocks, int groups, int n, size_t stride){
    switch(n) {
#define PC_DENSE_NR(N) case N:pc_dense(w,act,dst,blocks,groups,N, stride, 2);break
        PC_DENSE_NR(1);PC_DENSE_NR(2);PC_DENSE_NR(3);
        PC_DENSE_NR(4);PC_DENSE_NR(5);PC_DENSE_NR(6);
#undef PC_DENSE_NR
        default:abort();
    }
}
#endif
