/* GCC x86-64 correctness check. Build with the deployed s4-many.h on the
   include path and pc-kernel.h beside this file. Requires AVX-512 VNNI. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "s4-many.h"
#include "q2-oracle.h"
#include "pc-kernel.h"

enum { PC_MAX_ROWS = 160, PC_MAX_BLOCKS = 20, PC_WIDTH = 6 };
static uint32_t pc_seed = 0x5b3a1761u;
static uint32_t pc_random(void) {
    pc_seed ^= pc_seed << 13;
    pc_seed ^= pc_seed >> 17;
    pc_seed ^= pc_seed << 5;
    return pc_seed;
}
static uint32_t pc_bits(float f) {
    uint32_t v;
    memcpy(&v, &f, 4);
    return v;
}
static void pc_put_bits(float *p, uint32_t v) { memcpy(p, &v, 4); }
static void pc_put_u16(unsigned char *p, uint16_t v) { memcpy(p, &v, 2); }

static void pc_fill_weights(unsigned char *p, int rows, int blocks) {
    static const uint16_t scales[] = {
        0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x2800,
        0x3555, 0x3c00, 0xbc00, 0x4000, 0x4200
    };
    for (int i = 0; i < rows * blocks; ++i, p += 84) {
        for (int j = 0; j < 80; ++j) p[j] = (unsigned char)pc_random();
        uint16_t d = scales[pc_random() % (sizeof scales / sizeof scales[0])];
        uint16_t m = (i % 3 == 0) ? d :
            scales[pc_random() % (sizeof scales / sizeof scales[0])];
        pc_put_u16(p + 80, d);
        pc_put_u16(p + 82, m);
    }
}
static void pc_fill_acts(unsigned char *p, int blocks, int token) {
    for (int b = 0; b < blocks; ++b, p += 292) {
        float d = ((int)(pc_random() % 2001) - 1000) * 0.000017f;
        if ((b + token) % 5 == 0) d = 0.125f;
        memcpy(p, &d, 4);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) {
                int v = (int)(pc_random() & 255u) - 128;
                if (j == 0) v = -128;
                if (j == 1) v = 127;
                p[4 + 16*g + j] = (unsigned char)v;
                sum += v;
            }
            pc_put_u16(p + 260 + 2*g, (uint16_t)sum);
        }
    }
}

int main(void) {
    static const int lengths[] = {1, 2, 3, 5, 7, 17, 72, 160};
    const uint32_t guard = 0x7fc12345u;
    size_t capacity = (size_t)PC_MAX_ROWS * PC_MAX_BLOCKS * 84 + 127;
    unsigned char *raw = (unsigned char *)malloc(capacity);
    if (!raw) { fprintf(stderr, "allocation failed\n"); return 2; }
    unsigned char *aligned = (unsigned char *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
    unsigned char xb[PC_WIDTH][PC_MAX_BLOCKS * 292 + 64];
    const unsigned char *acts[PC_WIDTH];
    float ref[PC_WIDTH][PC_MAX_ROWS + 2], got[PC_WIDTH][PC_MAX_ROWS + 2];
    float expected[PC_WIDTH][PC_MAX_ROWS];
    float *rptr[PC_WIDTH], *gptr[PC_WIDTH];
    unsigned long long comparisons = 0, calls = 0, guards = 0;
    for (int shape = 0; shape < 2; ++shape) {
        int blocks = shape ? 9 : 20;
        for (int offset = 0; offset < 64; ++offset) {
            int rows = lengths[offset % (sizeof lengths / sizeof lengths[0])];
            unsigned char *w = aligned + offset;
            pc_fill_weights(w, rows, blocks);
            for (int k = 0; k < PC_WIDTH; ++k) {
                unsigned char *p = xb[k] + ((offset * 7 + k * 13) & 63);
                acts[k] = p;
                pc_fill_acts(p, blocks, k);
                rptr[k] = ref[k] + 1;
                gptr[k] = got[k] + 1;
                for (int r = 0; r < rows; ++r)
                    expected[k][r] = pc_q2_oracle(w + (size_t)r * blocks * 84, p, blocks);
            }
            for (int active = 1; active <= PC_WIDTH; ++active) {
                for (int k = 0; k < PC_WIDTH; ++k)
                    for (int r = 0; r < PC_MAX_ROWS + 2; ++r) {
                        pc_put_bits(&ref[k][r], guard);
                        pc_put_bits(&got[k][r], guard);
                    }
                s4_vnni_many(w, acts, rptr, rows, blocks, active);
                pc_many(w, acts, gptr, rows, blocks, active);
                ++calls;
                for (int k = 0; k < PC_WIDTH; ++k)
                    for (int r = 0; r < PC_MAX_ROWS + 2; ++r) {
                        uint32_t a = pc_bits(ref[k][r]), b = pc_bits(got[k][r]);
                        int valid = k < active && r >= 1 && r <= rows;
                        uint32_t e = valid ? pc_bits(expected[k][r-1]) : guard;
                        if (a != e || b != e) {
                            fprintf(stderr, "FAIL blocks=%d offset=%d rows=%d active=%d token=%d slot=%d oracle=%08x control=%08x candidate=%08x\n",
                                    blocks, offset, rows, active, k, r, e, a, b);
                            free(raw);
                            return 1;
                        }
                        if (valid) ++comparisons; else ++guards;
                    }
            }
        }
    }
    printf("PASS calls=%llu outputs=%llu canary_slots=%llu blocks=20,9 widths=1..6 offsets=0..63\n",
           calls, comparisons, guards);
    free(raw);
    return 0;
}
