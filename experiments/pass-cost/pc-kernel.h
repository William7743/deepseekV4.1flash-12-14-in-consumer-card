#pragma once
// Candidate: two outputs per accumulator, retaining eight lanes per row.
// Input and weight bytes keep the existing Q8_K/Q2_K layout.
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define PC_INLINE static inline __attribute__((always_inline))
PC_INLINE void pc_pair_rows(const uint8_t *w,const uint8_t *const *a,
                 float *const *dst,int rows,int blocks,int width) {
    const int pitch=blocks*84;
    _Alignas(64) __m512i x[6][20][4];
    _Alignas(64) __m512i sum_x[6][20];
    float sx[6][20];
    for(int col=0;col<width;col++)for(int b=0;b<blocks;b++){
        const uint8_t *act=a[col]+292*b;
        memcpy(&sx[col][b],act,4);
        sum_x[col][b]=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(act+260)));
#pragma GCC unroll 4
        for(int h=0;h<4;h++){
            __m256i lo=_mm256_loadu_si256((const __m256i*)(act+4+32*h));
            __m256i hi=_mm256_loadu_si256((const __m256i*)(act+132+32*h));
            x[col][b][h]=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
        }
    }
    // Interleave two [d,dm] half pairs. For each row use its own two
    // multipliers in that row's original eight floating-point lanes.
    const __m512i split=_mm512_maskz_set1_epi32(0xff00,2);
    const __m512i split1=_mm512_add_epi32(split,_mm512_set1_epi32(1));
    // Walk the first and second halves as two contiguous streams. A
    // 72-row gate tile and a 160-row down tile both span 120,960 bytes.
    const int span=rows/2;
    const int gap=pitch*span;
    for(int j0=0;j0<rows/2;j0++){
        const int i=j0;
        __m512 acc[6];
        for(int t=0;t<width;t++)acc[t]=_mm512_setzero_ps();
#pragma GCC unroll 1
        for(int k=0;k<blocks;k++){
            const uint8_t *p=w+i*pitch+k*84;
            __m128i scales[2];
            __m512i source[2],mag[2],sum[2][6];
            int32_t f0,f1;
            memcpy(&f0,p+80,4);memcpy(&f1,p+gap+80,4);
            const __m128 factors=_mm_cvtph_ps(_mm_insert_epi32(_mm_cvtsi32_si128(f0),f1,1));
#pragma GCC unroll 2
            for(int j=0;j<2;j++){
                const uint8_t *base=p+j*gap;
                scales[j]=_mm_loadu_si128((const __m128i*)base);
                source[j]=_mm512_loadu_si512(base+16);
                mag[j]=_mm512_broadcast_i32x4(_mm_and_si128(scales[j],_mm_set1_epi8(15)));
                for(int t=0;t<width;t++)sum[j][t]=_mm512_setzero_si512();
            }
            __m256i high=_mm256_inserti128_si256(_mm256_castsi128_si256(scales[0]),scales[1],1);
            __m512i mins=_mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(high,4),_mm256_set1_epi8(15)));
#pragma GCC unroll 4
            for(int h=0;h<4;h++){
#pragma GCC unroll 2
                for(int j=0;j<2;j++){
                    const __m512i z=_mm512_and_si512(_mm512_srli_epi16(source[j],2*h),_mm512_set1_epi8(3));
                    const __m512i s=s4_scales(mag[j],h);
                    const __m512i u=_mm512_mullo_epi16(z,s);
#pragma GCC unroll 6
                    for(int t=0;t<width;t++){
                        if(width==1) {
                            sum[j][t]=_mm512_dpwssd_epi32(sum[j][t],s,_mm512_maddubs_epi16(z,x[t][k][h]));
                        } else {
                            sum[j][t]=_mm512_dpbusd_epi32(sum[j][t],u,x[t][k][h]);
                        }
                    }
                }
            }
#pragma GCC unroll 6
            for(int t=0;t<width;t++){
                // Combine the two integer halves within each original row.
                const __m512i dot=_mm512_add_epi32(
                    _mm512_shuffle_i64x2(sum[0][t],sum[1][t],0x44),
                    _mm512_shuffle_i64x2(sum[0][t],sum[1][t],0xee));
                const __m512i neg=_mm512_madd_epi16(mins,sum_x[t][k]);
                __m128 scaled=_mm_mul_ps(factors,_mm_set1_ps(sx[t][k]));
                __m512 all=_mm512_castps128_ps512(scaled);
                __m512 d=_mm512_permutexvar_ps(split,all);
                __m512 dm=_mm512_permutexvar_ps(split1,all);
                acc[t]=_mm512_fnmadd_ps(dm,_mm512_cvtepi32_ps(neg),acc[t]);
                acc[t]=_mm512_fmadd_ps(d,_mm512_cvtepi32_ps(dot),acc[t]);
            }
        }
        for(int t=0;t<width;t++){
            dst[t][i]=s4_reduce_8(_mm512_castps512_ps256(acc[t]));
            dst[t][i+span]=s4_reduce_8(_mm512_extractf32x8_ps(acc[t],1));
        }
    }
    if(rows&1){
        float *tail[6];
        for(int t=0;t<width;t++)tail[t]=dst[t]+rows-1;
        s4_vnni_many(w+(size_t)(rows-1)*pitch,a,tail,1,blocks,width);
    }
}
static void pc_many(const void *w,const unsigned char *const *x,float *const *dst,int rows,int nb,int width){
    if(rows<2 || (nb!=9 && nb!=20)) {
        s4_vnni_many(w,x,dst,rows,nb,width);
        return;
    }
    const uint8_t *p=(const uint8_t*)w;
    switch(width){
#define PC_WIDTH_CASE(N) case N:pc_pair_rows(p,x,dst,rows,nb,N);break
        PC_WIDTH_CASE(1); PC_WIDTH_CASE(2); PC_WIDTH_CASE(3);
        PC_WIDTH_CASE(4); PC_WIDTH_CASE(5); PC_WIDTH_CASE(6);
#undef PC_WIDTH_CASE
        default:abort();
    }
}
#undef PC_INLINE
#endif
