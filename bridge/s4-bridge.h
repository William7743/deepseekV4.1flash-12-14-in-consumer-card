#pragma once
#include <stdint.h>
#define S4_BRIDGE_MAGIC UINT64_C(0x4252494447455138)
struct s4_bridge {
    uint64_t magic;
    void * device_weights;
    int blocks,rows,planes;
    void (*forward)(const struct s4_bridge*, const void*, float*, int);
    void (*release)(struct s4_bridge*);
};
