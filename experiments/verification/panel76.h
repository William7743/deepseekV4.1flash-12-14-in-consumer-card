#pragma once
#include <assert.h>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
// Immutable packed Q8_K activation. Its lifetime can span multiple weight tiles.
struct panel76 {
    _Alignas(64) __m512i x[20][4];
    _Alignas(64) __m512i sum_x[20];
    _Alignas(64) float sx[20];
};

static inline void panel76_pack(struct panel76 *p,const unsigned char *act,int blocks) {
    assert(blocks > 0 && blocks <= 20);
    for(int b=0;b<blocks;b++,act+=292){
        memcpy(&p->sx[b],act,4);
        p->sum_x[b]=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(act+260)));
#pragma GCC unroll 4
        for(int h=0;h<4;h++){
            __m256i lo=_mm256_loadu_si256((const __m256i*)(act+4+32*h));
            __m256i hi=_mm256_loadu_si256((const __m256i*)(act+132+32*h));
            p->x[b][h]=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
        }
    }
}

// Identical paired-row arithmetic and reduction order to pc_pair_rows.
static inline __attribute__((always_inline)) void panel76_pair_rows(
    const unsigned char *w,const struct panel76 *const *panels,
    float *const *dst,int rows,int blocks,int width) {
    const int pitch=blocks*84;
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
                            sum[j][t]=_mm512_dpwssd_epi32(sum[j][t],s,_mm512_maddubs_epi16(z,panels[t]->x[k][h]));
                        } else {
                            sum[j][t]=_mm512_dpbusd_epi32(sum[j][t],u,panels[t]->x[k][h]);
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
                const __m512i neg=_mm512_madd_epi16(mins,panels[t]->sum_x[k]);
                __m128 scaled=_mm_mul_ps(factors,_mm_set1_ps(panels[t]->sx[k]));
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
}

static void panel76_many(const unsigned char *weights,const struct panel76 *const *panels,
                        float *const *dst,int rows,int blocks,int width) {
    assert(rows >= 0 && rows % 2 == 0 && blocks > 0 && blocks <= 20);
    switch(width){
#define PANEL76_WIDTH_CASE(N) case N:panel76_pair_rows(weights,panels,dst,rows,blocks,N);break
        PANEL76_WIDTH_CASE(1); PANEL76_WIDTH_CASE(2); PANEL76_WIDTH_CASE(3);
        PANEL76_WIDTH_CASE(4); PANEL76_WIDTH_CASE(5); PANEL76_WIDTH_CASE(6);
#undef PANEL76_WIDTH_CASE
        default:abort();
    }
}
#endif
