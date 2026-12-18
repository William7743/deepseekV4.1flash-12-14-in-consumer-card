#ifndef PC_Q2_ORACLE_H
#define PC_Q2_ORACLE_H

#include <stdint.h>
#include <string.h>
#include <math.h>

/* Inputs use the deployed little-endian Q2_K (84 B) and Q8_K (292 B) layout. */
static inline uint16_t pc_q2_u16(const unsigned char *p) {
    return (uint16_t)((unsigned)p[0] | ((unsigned)p[1] << 8));
}

static inline float pc_q2_f16(const unsigned char *p) {
    uint32_t h = pc_q2_u16(p), sign = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, bits;
    if (e == 0) {
        if (!m) bits = sign;
        else {
            unsigned shift = 0;
            while (!(m & 1024u)) { m <<= 1; ++shift; }
            bits = sign | ((113u - shift) << 23) | ((m & 1023u) << 13);
        }
    } else if (e == 31) bits = sign | 0x7f800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* Each FP lane collects four adjacent bytes from each 32-byte slice, then
   combines the corresponding slice 128 coordinates later. The stored Q8 sums
   feed the minimum correction, in adjacent pairs per lane. */
static float pc_q2_oracle(const unsigned char *w, const unsigned char *x, int blocks) {
    float acc[8] = {0};
    for (int b = 0; b < blocks; ++b, w += 84, x += 292) {
        float dx;
        memcpy(&dx, x, 4);
        float d = pc_q2_f16(w + 80), dm = pc_q2_f16(w + 82);
        float negscale = -dm * dx, posscale = d * dx;
        int32_t dot[8] = {0};
        for (int h = 0; h < 4; ++h) {
            for (int j = 0; j < 64; ++j) {
                int group = j / 16;
                int si = (group < 2 ? group : group + 6) + 2*h;
                int z = (w[16+j] >> (2*h)) & 3;
                int xi = (j < 32 ? 0 : 128) + 32*h + (j & 31);
                int xv = x[4+xi] < 128 ? x[4+xi] : (int)x[4+xi] - 256;
                dot[(j / 4) & 7] += z * (w[si] & 15) * xv;
            }
        }
        for (int l = 0; l < 8; ++l) {
            int32_t neg = 0;
            for (int g = 2*l; g < 2*l+2; ++g) {
                int sum = (int)pc_q2_u16(x + 260 + 2*g);
                if (sum >= 32768) sum -= 65536;
                neg += sum * (w[g] >> 4);
            }
            acc[l] = fmaf(negscale, (float)neg, acc[l]);
            acc[l] = fmaf(posscale, (float)dot[l], acc[l]);
        }
    }
    float a0 = acc[0] + acc[4], a1 = acc[1] + acc[5];
    float a2 = acc[2] + acc[6], a3 = acc[3] + acc[7];
    return (a0 + a2) + (a1 + a3);
}
#endif
