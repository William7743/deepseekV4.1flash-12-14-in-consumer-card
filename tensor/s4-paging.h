#pragma once

#if defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>
#include <stdint.h>

// Hints apply strictly to this process's expert mappings. The kernels always
// read the original weight pages. The kernel may ignore the hints.
static void s4_expert_hints(const void *weights, size_t bytes, int count, const int64_t *counts, int ith,
                            int nth) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page < 4096 || (page & (page - 1)))
        return;
    const size_t ps = (size_t)page;
    if (ith == 0) {
        static _Thread_local const void *active[128];
        static _Thread_local int nactive;
        bool have = false;
        for (int i = 0; i < nactive; i++) {
            if (active[i] == weights) {
                have = true;
                break;
            }
        }
        if (!have && nactive < 128) {
            const uintptr_t p = (uintptr_t)weights;
            const uintptr_t a = p & ~(ps - 1);
            if (madvise((void *)a, bytes * count + (p - a), MADV_RANDOM) == 0)
                active[nactive++] = weights;
        }
    }
    // A projection can straddle pages. Inspect the whole range even when
    // the first page is present due to an adjacent expert.
    for (int e = ith; e < count; e += nth) {
        if (!counts[e])
            continue;
        const uintptr_t p = (uintptr_t)weights + bytes * e;
        const uintptr_t a = p & ~(ps - 1);
        const size_t n = ((p - a) + bytes + ps - 1) / ps;
        unsigned char residency[1024];
        if (n > sizeof(residency) || mincore((void *)a, n * ps, residency) != 0)
            continue;
        for (size_t k = 0; k < n; k++) {
            if (!(residency[k] & 1)) {
                (void)madvise((void *)(a + k * ps), ps * (n - k), MADV_WILLNEED);
                break;
            }
        }
    }
}
#endif
