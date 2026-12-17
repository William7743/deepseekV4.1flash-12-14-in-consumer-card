#pragma once
#if defined(__linux__) && defined(__x86_64__) && defined(__AMX_INT8__) && defined(__AVX512BW__)
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>

// The ordinary tiled Q2_K x Q8_K branch computes a sum of products per
// 16 columns, then applies scale and min as integers. Distribute the scale
// into the 2-bit values first. The resulting bytes are in [0,45].
typedef struct {
    uint8_t palette, start, pad[14];
    uint16_t cols[16];
    uint8_t rows[16];
} s4am_layout;
typedef struct __attribute__((aligned(64))) {
    uint32_t data[4][16][16];
    uint8_t lo[4][16][4],hi[4][16][4];
    float d[16];
} s4am_pack;
static inline int s4am_permit(void) {
    static __thread int available;
    if (!available) {
        unsigned long enabled=0;
        available=(syscall(SYS_arch_prctl,0x1023,18)==0 &&
                   syscall(SYS_arch_prctl,0x1022,&enabled)==0 &&
                   (enabled&(1UL<<18))) ? 1 : -1;
    }
    return available==1;
}
static inline void s4am_act(s4am_pack *dst, const unsigned char *x,
                            const int32_t *map, int nx, int count, int nb) {
    for (int j=0;j<16;j++) {
        const int r=j<count?j:0;
        const int pos=map[2*r]%nx+map[2*r+1]*nx;
        for(int k=0;k<nb;k++) {
            s4am_pack *b=dst+k;
            const unsigned char *p=x+(pos*nb+k)*292;
            memcpy(&b->d[j],p,4);
            // Four consecutive bytes in a destination row describe four
            // consecutive K values for the same token. Order the low and
            // high halves as they will be extracted from the Q2 bytes.
            for(int s=0;s<4;s++){
                for(int i=0;i<8;i++){
                    memcpy(&b->data[s][i][j],p+4+s*32+i*4,4);
                    memcpy(&b->data[s][8+i][j],p+4+128+s*32+i*4,4);
                }
                for(int i=0;i<4;i++){
                    b->lo[s][j][i]=p[260+s*8+i*2];
                    b->hi[s][j][i]=p[261+s*8+i*2];
                }
            }
        }
    }
}
static inline void s4am_unpack(const unsigned char *p,int nb,
                              uint8_t w[4][16][64],uint8_t mins[16][16]) {
    const __m512i indices=_mm512_setr_epi32(
        0,0,0,0,0x00010001,0x00010001,0x00010001,0x00010001,
        0x00080008,0x00080008,0x00080008,0x00080008,
        0x00090009,0x00090009,0x00090009,0x00090009);
    const __m512i three=_mm512_set1_epi8(3);
    for (int i=0;i<16;i++,p+=nb*84) {
        const __m512i bits=_mm512_loadu_si512((const void*)(p+16));
        const __m128i sm=_mm_loadu_si128((const __m128i*)p);
        _mm_store_si128((__m128i*)mins[i],_mm_and_si128(_mm_srli_epi16(sm,4),_mm_set1_epi8(15)));
        const __m512i scales=_mm512_cvtepu8_epi32(_mm_and_si128(sm,_mm_set1_epi8(15)));
        // Low half of each word carries a 4-bit scale. Since products
        // fit a byte, a word multiply gives two independent products.
#define S4AM_EXPAND(j) do { \
        const __m512i ix=_mm512_slli_epi16(_mm512_add_epi16(indices,_mm512_set1_epi16(2*j)),1); \
        const __m512i s=_mm512_permutexvar_epi16(ix,scales); \
        const __m512i codes=_mm512_and_si512(_mm512_srli_epi16(bits,2*j),three); \
        _mm512_store_si512((void*)w[j][i],_mm512_mullo_epi16(codes,s)); \
        } while(0)
        S4AM_EXPAND(0);S4AM_EXPAND(1);S4AM_EXPAND(2);S4AM_EXPAND(3);
#undef S4AM_EXPAND
    }
}
static inline void s4am_core(const unsigned char *p,int nb,const s4am_pack *b,float out[16][16]) {
    uint8_t w[4][16][64] __attribute__((aligned(64)));
    uint8_t mins[16][16] __attribute__((aligned(64)));
    int32_t dot[16][16] __attribute__((aligned(64)));
    int32_t low[16][16] __attribute__((aligned(64)));
    int32_t high[16][16] __attribute__((aligned(64)));
    memset(out,0,16*16*4);
    for(int k=0;k<nb;k++,b++,p+=84) {
        s4am_unpack(p,nb,w,mins);
        __asm__ volatile ("" ::: "memory");
        _tile_zero(0);
        _tile_zero(6);
        _tile_zero(7);
        _tile_loadd(3,mins,16);
        _tile_loadd(4,b->lo,64);
        _tile_loadd(5,b->hi,64);
        _tile_dpbsud(6,3,4);
        _tile_dpbssd(7,3,5);
        _tile_stored(6,low,64);
        _tile_stored(7,high,64);
        for(int j=0;j<4;j++) {
            _tile_loadd(1,w[j],64);
            _tile_loadd(2,b->data[j],64);
            _tile_dpbssd(0,1,2);
        }
        _tile_stored(0,dot,64);
        __asm__ volatile ("" ::: "memory");
        const __m512 da=_mm512_load_ps(b->d);
        for(int i=0;i<16;i++) {
            uint16_t dw,dm;
            memcpy(&dw,p+nb*i*84+80,2);
            memcpy(&dm,p+nb*i*84+82,2);
            __m512i mn=_mm512_add_epi32(_mm512_load_si512((const void*)low[i]),
                                _mm512_slli_epi32(_mm512_load_si512((const void*)high[i]),8));
            __m512i main=_mm512_load_si512((const void*)dot[i]);
            __m512 f=_mm512_mul_ps(_mm512_set1_ps(_cvtsh_ss(dw)),_mm512_cvtepi32_ps(main));
            f=_mm512_fnmadd_ps(_mm512_set1_ps(_cvtsh_ss(dm)),_mm512_cvtepi32_ps(mn),f);
            _mm512_store_ps(out[i],_mm512_fmadd_ps(f,da,_mm512_load_ps(out[i])));
        }
    }
}
// All weights retain the 84-byte GGUF block layout, including both FP16
// scales. Original routed (expert,token) indices are used for outputs.
static inline int s4am_compute(const unsigned char *w,const unsigned char *x,float *y,
                               int nb,int nr,int nx,int count,const int32_t *map,
                               size_t n1,size_t n2,int ith,int nth,int verify) {
    if(count<8 || count>2048 || (nb!=9 && nb!=20) || nr%64 || !s4am_permit())return 0;
    const int first=(nr/64*ith/nth)*64;
    const int last=(nr/64*(ith+1)/nth)*64;
    if(first==last)return 1;
    const s4am_layout cfg __attribute__((aligned(64))) =
        {1,0,{0},{64,64,64,16,64,64,64,64},{16,16,16,16,4,4,16,16}};
    __asm__ volatile ("" ::: "memory");
    _tile_loadconfig(&cfg);
    s4am_pack b[20];
    for(int j=0;j<count;j+=16) {
        const int n=(count-j<16)?count-j:16;
        s4am_act(b,x,map+2*j,nx,n,nb);
        int idx[16]={0};
        for(int i=0;i<n;i++)
            idx[i]=(int)(map[2*(i+j)]*n1+map[2*(i+j)+1]*n2);
        const __m512i offset=_mm512_loadu_si512((void*)idx);
        const unsigned mask=(1u<<n)-1;
        for(int r=first;r<last;r+=16) {
            float out[16][16] __attribute__((aligned(64)));
            s4am_core(w+r*nb*84,nb,b,out);
            for(int i=0;i<16;i++) {
                if (verify) {
                    __m512 old=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offset,y+r+i,1);
                    if ((unsigned)_mm512_cmpneq_epi32_mask(_mm512_castps_si512(old),
                            _mm512_castps_si512(_mm512_load_ps(out[i])))&mask) {
                        _tile_release();
                        return -1;
                    }
                } else _mm512_mask_i32scatter_ps(y+r+i,mask,offset,_mm512_load_ps(out[i]),1);
            }
        }
    }
    _tile_release();
    return 1;
}
#endif
