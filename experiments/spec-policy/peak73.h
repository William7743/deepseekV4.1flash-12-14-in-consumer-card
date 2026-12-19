#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sp73 {
// A tie, non-finite input or empty vector must take the original sampler
// path. Never introduce a different tie-breaker.
inline int peak(const float *p,int n) {
    if (!p || n<=0) return -1;
    float largest=-std::numeric_limits<float>::infinity();
    int i=0;
#if defined(__AVX2__)
    if (n>=8) {
        __m256 best=_mm256_set1_ps(largest), bad=_mm256_setzero_ps();
        const __m256 limit=_mm256_set1_ps(std::numeric_limits<float>::max());
        const __m256 abs_mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for(; i<=n-8; i+=8) {
            const __m256 x=_mm256_loadu_ps(p+i);
            bad=_mm256_or_ps(bad,_mm256_cmp_ps(_mm256_and_ps(x,abs_mask),limit,_CMP_NLE_UQ));
            best=_mm256_max_ps(x,best);
        }
        if (_mm256_movemask_ps(bad))return -1;
        alignas(32) float v[8];
        _mm256_store_ps(v,best);
        for (float x:v) if (x>largest)largest=x;
    }
#endif
    for(;i<n;++i) {
        if(!std::isfinite(p[i]))return -1;
        if(p[i]>largest)largest=p[i];
    }
    int found=-1;
    i=0;
#if defined(__AVX2__)
    const __m256 key=_mm256_set1_ps(largest);
    for(;i<=n-8;i+=8) {
        unsigned mask=(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p+i),key,_CMP_EQ_OQ));
        if(!mask)continue;
        if(found>=0 || (mask&(mask-1)))return -1;
        found=i+__builtin_ctz(mask);
    }
#endif
    for(;i<n;++i) if(p[i]==largest){
        if(found>=0)return -1;
        found=i;
    }
    return found;
}
} // namespace sp73
