#pragma once
// A vector Q8_K encoder for finite activations. Preserve the sign of the
// first absolute maximum and round the scaled product only after multiplication.
// The destination is opaque, allowing byte-aligned GGML workspaces.
static inline void s44_pack(const float *src, void *buffer, int n) {
    _Static_assert(sizeof(block_q8_K)==292, "unexpected Q8_K ABI");
    const unsigned mode=_mm_getcsr();
    if ((mode&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST || n%256) {
        type_traits_cpu[GGML_TYPE_Q8_K].from_float(src,buffer,n);
        return;
    }
    for(int offset=0;offset<n;offset+=256) {
        const float *x=src+offset;
        uint8_t *y=(uint8_t*)buffer+(offset/256)*292;
        __m512 hi=_mm512_setzero_ps();
        __mmask16 bad=0;
        for(int j=0;j<256;j+=16) {
            const __m512 value=_mm512_abs_ps(_mm512_loadu_ps(x+j));
            hi=_mm512_max_ps(hi,value);
            bad|=_mm512_cmp_ps_mask(value,_mm512_set1_ps(0x1.fffffep127f),_CMP_NLE_UQ);
        }
        const float amax=_mm512_reduce_max_ps(hi);
        if (bad || !(amax>=0x1p-117f && amax<=0x1p110f)) {
            memset(y,0,292);
            type_traits_cpu[GGML_TYPE_Q8_K].from_float(x,y,256);
            continue;
        }
        int arg=0;
        for(int j=0;j<256;j+=16) {
            unsigned mask=_mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x+j)),_mm512_set1_ps(amax),_CMP_EQ_OQ);
            if(mask){arg=j+__builtin_ctz(mask);break;}
        }
        const float inverse=-127.f/x[arg],d=1.f/inverse;
        memcpy(y,&d,sizeof(d));
        for(int j=0;j<16;++j){
            __m512 v=_mm512_mul_ps(_mm512_set1_ps(inverse),_mm512_loadu_ps(x+16*j));
            __m128i q=_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v));
            _mm_storeu_si128((__m128i*)(y+4+j*16),q);
            __m128i sum=_mm_sad_epu8(_mm_xor_si128(q,_mm_set1_epi8(-128)),_mm_setzero_si128());
            int16_t z=(int16_t)(_mm_cvtsi128_si32(sum)+_mm_extract_epi32(sum,2)-2048);
            memcpy(y+260+2*j,&z,2);
        }
    }
}
