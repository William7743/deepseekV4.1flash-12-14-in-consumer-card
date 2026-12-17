#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
// Q8_0 block scale plus 32 signed bytes. Keep the original groups of
// four products, eight independent FP32 chains and 4,2,1 reduction.
typedef struct __attribute__((aligned(64))) {
    __m512i data[4];
    __m512 scale[4];
} s4h8_w;
typedef struct __attribute__((aligned(64))) {
    __m256i data[4],bias[4];
    float scale[4];
} s4h8_a;
static inline int s4h8_prepare_x(s4h8_a *pack,const unsigned char *a,int blocks,int n,int remaining) {
    __m256i s=_mm256_set1_epi8(-128);
    int all=0;
    for(int k=0;k<blocks;k++) {
        for (int i=0;i<4;i++) {
            const unsigned char *p=a+34*((n+(i<remaining?i:0))*blocks+k);
            uint16_t f;memcpy(&f,p,2);
            pack[k].scale[i]=_cvtsh_ss(f);
            __m256i b=_mm256_loadu_si256((const __m256i*)(p+2));
            all|=_mm256_movemask_epi8(_mm256_cmpeq_epi8(b,s));
            pack[k].data[i]=b;
            pack[k].bias[i]=_mm256_sub_epi32(_mm256_setzero_si256(),
                       _mm256_dpbusd_epi32(_mm256_setzero_si256(),s,b));
        }
    }
    return all==0;
}
static inline void s4h8_prepare_w(s4h8_w *pack,const unsigned char *a,int blocks) {
    for(int k=0;k<blocks;k++) {
        for (int i=0;i<4;i++) {
            const unsigned char *p=a+34*(2*i*blocks+k);
            uint16_t lo,hi;
            memcpy(&lo,p,2);
            memcpy(&hi,p+34*blocks,2);
            __m512 s=_mm512_set1_ps(_cvtsh_ss(lo));
            pack[k].scale[i]=_mm512_mask_mov_ps(s,0xff00,_mm512_set1_ps(_cvtsh_ss(hi)));
            __m256i u=_mm256_loadu_si256((const __m256i*)(p+2));
            __m256i v=_mm256_loadu_si256((const __m256i*)(p+34*blocks+2));
            __m512i q=_mm512_inserti64x4(_mm512_castsi256_si512(u),v,1);
            pack[k].data[i]=_mm512_xor_si512(q,_mm512_set1_epi8(-128));
        }
    }
}
static inline __m256 s4h8_finish(__m512 a,__m512 b,__m512 c,__m512 d) {
    __m512 ab0=_mm512_shuffle_f32x4(a,b,0x88);
    __m512 ab1=_mm512_shuffle_f32x4(a,b,0xdd);
    __m512 cd0=_mm512_shuffle_f32x4(c,d,0x88);
    __m512 cd1=_mm512_shuffle_f32x4(c,d,0xdd);
    __m512 ab=_mm512_add_ps(ab0,ab1), cd=_mm512_add_ps(cd0,cd1);
    __m512i lo=_mm512_setr_epi32(0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29);
    __m512i hi=_mm512_setr_epi32(2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31);
    __m512 e=_mm512_add_ps(_mm512_permutex2var_ps(ab,lo,cd),_mm512_permutex2var_ps(ab,hi,cd));
    __m512i pair=_mm512_setr_epi32(0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15);
    e=_mm512_permutexvar_ps(pair,e);
    return _mm256_add_ps(_mm512_castps512_ps256(e),_mm512_extractf32x8_ps(e,1));
}
static inline void s4h8_apply(const s4h8_w *w,const s4h8_a *a,float *y,int blocks,int rows,int remain) {
    __m512 acc[4][4]={0};
    for(int k=0;k<blocks;k++){
        __m512i wi[4];
        __m512 ds[4];
        for(int i=0;i<4;i++){
            wi[i]=w[k].data[i];ds[i]=w[k].scale[i];
        }
        for(int t=0;t<4;t++) {
            const __m512i x=_mm512_broadcast_i64x4(a[k].data[t]);
            const __m512i bias=_mm512_broadcast_i64x4(a[k].bias[t]);
            const __m512 da=_mm512_set1_ps(a[k].scale[t]);
            for(int i=0;i<4;i++){
                const __m512i raw=_mm512_dpbusd_epi32(bias,wi[i],x);
                acc[t][i]=_mm512_fmadd_ps(_mm512_mul_ps(ds[i],da),
                                          _mm512_cvtepi32_ps(raw),acc[t][i]);
            }
        }
    }
    for(int t=0;t<4 && t<remain;t++)
        _mm256_storeu_ps(y+t*rows,s4h8_finish(acc[t][0],acc[t][1],acc[t][2],acc[t][3]));
}
static inline void s4h8_part(const unsigned char *w,const s4h8_a *a,float *y,
                             int blocks,int rows,int t,int groups,int ith,int nth) {
    s4h8_w local[256];
    const int count=rows/8*groups;
    for(int idx=count*ith/nth;idx<count*(ith+1)/nth;idx++){
        const int g=(idx*8)/rows;
        const int pos=idx*8-g*rows;
        s4h8_prepare_w(local,w+idx*8*34*blocks,blocks);
        for(int i=0;i<t;i+=4) {
            s4h8_apply(local,a+(g*((t+3)/4)+i/4)*blocks,y+(g*t+i)*rows+pos,blocks,rows,t-i);
        }
    }
}
