#pragma once
#include <stdint.h>
#include <stddef.h>
struct s4_pages {
    int count;
    size_t bytes;
    unsigned char *stage;
    const unsigned char *src[64];
    int slot[64];
};

#define S4_HYBRID_ABI UINT64_C(0x5334485942523034)
struct s4_ops {
    uint64_t abi;
    void (*rows)(const void *, const void *, void *, int, int, int, int, int, size_t, size_t, int);
    uint64_t (*submit)(const char *, const void *, const void *, const int *, int, int, int, int, int *,
                       struct s4_pages **, unsigned char *, const void *, void *);
    void (*complete)(void *, size_t, size_t);
    void (*ab)(const void *, const void *, const void *, float *, int);
    void (*shared_submit)(const void *, const void *, const void *, int);
    void (*shared_done)(void *, void *, int);
};
#ifdef __cplusplus
extern "C" {
#endif
const struct s4_ops *s4_get_ops(void);
#ifdef __cplusplus
}
#endif
