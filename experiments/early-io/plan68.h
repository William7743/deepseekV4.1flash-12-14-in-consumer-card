// One process, one active sequence. A plan owns no data pages. Its descriptors
// borrow normal ring slots under the same epoch as the eventual consumer.
#pragma once
#include <stdint.h>
#include <string.h>

enum { e68_groups = 36, e68_count = 108 };
struct e68_plan {
    const void * gate;
    unsigned epoch;
    int layer, n;
    int groups[e68_groups], map[e68_groups];
    unsigned char rank[384];  // one based early group number, zero for normal lookup
    const unsigned char * result[e68_count];
};

static inline int e68_choose(struct e68_plan *p, const int *all, int n,
                             const int *cold, int count) {
    if (n < 1 || n > e68_groups || count < 1 || count > n) return 0;
    unsigned char seen[384] = {0};
    for (int j = 0; j < n; ++j) {
        const int e = all[j];
        if ((unsigned)e >= 384 || seen[e]) return 0;
        seen[e] = 1;
    }
    for (int j = 0; j < count; ++j) {
        int e = cold[j];
        if ((unsigned)e >= 384 || seen[e] != 1) return 0;
        seen[e] = 2;
    }
    memset(p->rank, 0, sizeof(p->rank));
    p->n = count;
    for (int j = 0; j < count; ++j) {
        p->groups[j] = cold[j];
        p->rank[cold[j]] = (unsigned char)(j + 1);
        p->map[j] = -1;
    }
    return 1;
}

static inline int e68_attach(struct e68_plan *p, const int *cpu, int n) {
    if (p->n < 1 || p->n > n || n > e68_groups) return 0;
    unsigned char seen[384] = {0};
    int used = 0;
    for (int g = 0; g < n; ++g) {
        const int e = cpu[g];
        if ((unsigned)e >= 384 || seen[e]) return 0;
        seen[e] = 1;
        const int h = (int)p->rank[e] - 1;
        if (h < 0) continue;
        if (h >= p->n || p->groups[h] != e) return 0;
        p->map[h] = g;
        ++used;
    }
    return used == p->n;
}

static inline int e68_dest(const struct e68_plan *p, int descriptor, int key, unsigned epoch) {
    const int offset = descriptor - e68_count;
    if (!p->gate || p->epoch != epoch || offset < 0 || offset >= 3*p->n) return -1;
    const int g = offset/3, k = offset%3;
    if (p->map[g] < 0 || p->map[g] >= e68_groups ||
        key != 3*(p->layer*384 + p->groups[g]) + k) return -1;
    return 3*p->map[g] + k;
}
