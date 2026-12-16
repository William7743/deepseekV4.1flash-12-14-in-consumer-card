#pragma once
// Linux x86-64 only. Do not load a library from an untrusted path.
#include "s4-hybrid.h"
#include <pthread.h>
#include <dlfcn.h>

static const struct s4_ops *s4_runtime_ops = NULL;
static pthread_once_t s4_binding = PTHREAD_ONCE_INIT;

static void s4_bind_hybrid(void) {
    const char *lib = getenv("S4_HYBRID_LIB");
    if (!lib || !*lib)
        return;
    // Single model per process. Keep the handle for the lifetime of the server.
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        GGML_ABORT("Cannot load S4 hybrid extension: %s", dlerror());
    typedef const struct s4_ops *(*get_ops_t)(void);
    get_ops_t init;
    void *ptr = dlsym(h, "s4_get_ops");
    if (!ptr)
        GGML_ABORT("Missing s4_get_ops entry point");
    _Static_assert(sizeof(init) == sizeof(ptr), "Dynamically loaded function pointer size");
    memcpy(&init, &ptr, sizeof(init));
    s4_runtime_ops = init();
    if (!s4_runtime_ops || s4_runtime_ops->abi != S4_HYBRID_ABI || !s4_runtime_ops->rows ||
        !s4_runtime_ops->submit || !s4_runtime_ops->complete)
        GGML_ABORT("Incompatible S4 extension");
}

static const struct s4_ops *s4_hybrid(void) {
    pthread_once(&s4_binding, s4_bind_hybrid);
    return s4_runtime_ops;
}
