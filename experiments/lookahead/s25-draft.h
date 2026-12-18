#define S25_TABLE 1
#pragma once
// The three draft layers use MXFP4 x Q8_0. Process an even/odd pair of
// blocks in one vector. Each half retains its own eight FMA accumulators.
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && defined(__AVX512DQ__)
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#ifndef S25_ROWS
#define S25_ROWS 4
#endif
#ifndef S25_BIAS
#define S25_BIAS 1
#endif
static inline __m512 s25_scale2(float a, float b) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a)), _mm256_set1_ps(b), 1);
}
static inline float s25_sum(__m512 v) {
    __m256 y = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v,1));
    __m128 z = _mm_add_ps(_mm256_extractf128_ps(y,1), _mm256_castps256_ps128(y));
    z = _mm_add_ps(z,_mm_movehl_ps(z,z));
    return _mm_cvtss_f32(_mm_add_ss(z,_mm_movehdup_ps(z)));
}
struct s25_act {
    __m512i v;
    __m512 s;
#if S25_BIAS
    __m512i correction;
#endif
};
static inline int s25_pack(struct s25_act *a, const unsigned char *p, int pairs) {
    int bad=0;
    for (int k=0;k<pairs;k++,p+=68) {
        uint16_t x,y;
        memcpy(&x,p,2);
        memcpy(&y,p+34,2);
        a[k].s=s25_scale2(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x))),
                          _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y))));
        __m256i lo=_mm256_loadu_si256((const __m256i *)(p+2));
        __m256i hi=_mm256_loadu_si256((const __m256i *)(p+36));
        __m512i v=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
        a[k].v=v;
#if S25_BIAS
        // Correct the +12 bias in each four-byte dot in integer space.
        // The AVX2 reference wraps -(-128). Keep it on its original path.
        bad|=_mm512_cmpeq_epi8_mask(v,_mm512_set1_epi8(-128))!=0;
        a[k].correction=_mm512_sub_epi32(_mm512_setzero_si512(),
            _mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi8(12),v));
#endif
    }
    return !bad;
}
static inline __attribute__((always_inline)) __m512 s25_exp(const unsigned char *w, __m512i raw) {
#if defined(S25_TABLE)
    (void)raw;
    return s25_scale2(ggml_table_f32_e8m0_half[w[0]],ggml_table_f32_e8m0_half[w[17]]);
#else
    (void)w;
    const __m512i shuffle=_mm512_maskz_set1_epi32(0xff00,0x11111111);
    __m512i ex=_mm512_and_si512(_mm512_permutexvar_epi8(shuffle,raw),_mm512_set1_epi32(255));
    __m512i bits=_mm512_slli_epi32(_mm512_sub_epi32(ex,_mm512_set1_epi32(1)),23);
    __mmask16 tiny=_mm512_cmplt_epi32_mask(ex,_mm512_set1_epi32(2));
    bits=_mm512_mask_mov_epi32(bits,tiny,_mm512_sllv_epi32(_mm512_set1_epi32(0x200000),ex));
    return _mm512_castsi512_ps(bits);
#endif
}
static inline __attribute__((always_inline)) void s25_tiny(
        const unsigned char *weights, const struct s25_act *a, float **dest, int rows, int pairs, int width) {
    const __m512i pull=_mm512_set_epi64(0x21201f1e1d1c1b1aLL,0x1918171615141312LL,
       0x21201f1e1d1c1b1aLL,0x1918171615141312LL,0x100f0e0d0c0b0a09LL,
       0x0807060504030201LL,0x100f0e0d0c0b0a09LL,0x0807060504030201LL);
#if S25_BIAS
    const __m128i table=_mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0);
#else
    const __m128i table=_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
#endif
    const __m512i lut=_mm512_broadcast_i32x4(table);
    const int pitch=34*pairs;
    for(int i=0;i<rows;i+=S25_ROWS) {
        __m512 sum[S25_ROWS][4];
        for(int j=0;j<S25_ROWS;j++) for(int t=0;t<width;t++) sum[j][t]=_mm512_setzero_ps();
        for(int k=0;k<pairs;k++) {
#pragma GCC unroll 8
            for(int j=0;j<S25_ROWS;j++){
                const unsigned char *w=weights+(i+j)*pitch+k*34;
                __m512i raw=_mm512_maskz_loadu_epi8(0x3ffffffffULL,w);
                __m512i x=_mm512_permutexvar_epi8(pull,raw);
                x=_mm512_mask_srli_epi16(x,0xff00ff00u,x,4);
                x=_mm512_shuffle_epi8(lut,_mm512_and_si512(x,_mm512_set1_epi8(15)));
                const __m512 d=s25_exp(w,raw);
#pragma GCC unroll 4
                for(int t=0;t<width;t++){
                    const struct s25_act *act=a+t*pairs+k;
#if S25_BIAS
                    __m512i dot=_mm512_dpbusd_epi32(act->correction,x,act->v);
#else
                    __m512i y=_mm512_mask_sub_epi8(act->v,_mm512_movepi8_mask(x),_mm512_setzero_si512(),act->v);
                    __m512i dot=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_abs_epi8(x),y);
#endif
                    sum[j][t]=_mm512_fmadd_ps(_mm512_mul_ps(d,act->s),_mm512_cvtepi32_ps(dot),sum[j][t]);
                }
            }
        }
        for(int j=0;j<S25_ROWS;j++) for(int t=0;t<width;t++)dest[t][i+j]=s25_sum(sum[j][t]);
    }
}
static void s25_run(const unsigned char *w, const struct s25_act *a, float **y, int rows,int pairs,int width) {
    switch(width){
    case 1:s25_tiny(w,a,y,rows,pairs,1);break;
    case 2:s25_tiny(w,a,y,rows,pairs,2);break;
    case 3:s25_tiny(w,a,y,rows,pairs,3);break;
    case 4:s25_tiny(w,a,y,rows,pairs,4);break;
    default:abort();
    }
}
#endif
