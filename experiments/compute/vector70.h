#pragma once
// Same 32-bin cubic as gate70.cuh. Arm's numerical coefficients are
// distributed under the adjacent ARM-LICENSE. The CPU implementation operates
// on eight doubles per half, then rounds to float before the sigmoid division.
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#if defined(__AVX512DQ__) && defined(__AVX512F__)
static const double c70_scales[32] = {
    1.00000000000000000,
    1.02189714865411663,
    1.04427378242741375,
    1.06714040067682370,
    1.09050773266525769,
    1.11438674259589243,
    1.13878863475669156,
    1.16372485877757748,
    1.18920711500272103,
    1.21524735998046896,
    1.24185781207348400,
    1.26905095719173322,
    1.29683955465100964,
    1.32523664315974132,
    1.35425554693689265,
    1.38390988196383202,
    1.41421356237309515,
    1.44518080697704665,
    1.47682614593949935,
    1.50916442759342284,
    1.54221082540794074,
    1.57598084510788650,
    1.61049033194925428,
    1.64575547815396495,
    1.68179283050742900,
    1.71861929812247793,
    1.75625216037329945,
    1.79470907500310717,
    1.83400808640934243,
    1.87416763411029996,
    1.91520656139714740,
    1.95714412417540018
};
static inline __m256 c70_exp8(__m256 input) {
    __m512d scaled=_mm512_mul_pd(_mm512_cvtps_pd(input),_mm512_set1_pd(-0x1.71547652b82fep+5));
    __m512d k=_mm512_roundscale_pd(scaled, _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    __m512d r=_mm512_sub_pd(scaled,k);
    __m512i idx=_mm512_cvttpd_epi64(k);
    __m512i lanes=_mm512_and_si512(idx,_mm512_set1_epi64(31));
    __m512d m=_mm512_i64gather_pd(lanes,c70_scales,8);
    __m512i exponent=_mm512_slli_epi64(_mm512_srai_epi64(idx,5),52);
    m=_mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(m),exponent));
    __m512d left=_mm512_fmadd_pd(_mm512_set1_pd(0x1.c6af84b912394p-20),r,
                                 _mm512_set1_pd(0x1.ebfce50fac4f3p-13));
    __m512d right=_mm512_fmadd_pd(_mm512_set1_pd(0x1.62e42ff0c52d6p-6),r,_mm512_set1_pd(1.0));
    return _mm512_cvtpd_ps(_mm512_mul_pd(m,_mm512_fmadd_pd(left,_mm512_mul_pd(r,r),right)));
}
static inline int c70_clamped(float *dst, const float *a, const float *b, int n) {
    if(n%16 || (_mm_getcsr()&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST) return 0;
    const __m512 hi=_mm512_set1_ps(10.f), low=_mm512_set1_ps(-10.f);
    for(int i=0;i<n;i+=16) {
        __m512 x=_mm512_loadu_ps(a+i), y=_mm512_loadu_ps(b+i);
        if(_mm512_cmp_ps_mask(_mm512_abs_ps(x),_mm512_set1_ps(0x1.fffffep127f),_CMP_NLE_UQ) ||
           _mm512_cmp_ps_mask(_mm512_abs_ps(y),_mm512_set1_ps(0x1.fffffep127f),_CMP_NLE_UQ))return 0;
        x=_mm512_min_ps(x,hi);
        y=_mm512_max_ps(low,_mm512_min_ps(y,hi));
        const __m512 v=_mm512_max_ps(x,_mm512_set1_ps(-90.f));
        const __m256 e0=c70_exp8(_mm512_castps512_ps256(v));
        const __m256 e1=c70_exp8(_mm512_extractf32x8_ps(v,1));
        __m512 e=_mm512_insertf32x8(_mm512_castps256_ps512(e0),e1,1);
        _mm512_storeu_ps(dst+i,_mm512_mul_ps(_mm512_div_ps(x,_mm512_add_ps(e,_mm512_set1_ps(1.f))),y));
    }
    return 1;
}
#endif
