#pragma once
#if defined(__linux__) && defined(__AVX512F__)
#include <dlfcn.h>
#include <cstring>
#include <vector>
namespace s4_cont_index {
struct Bounds {
    alignas(64) int begin, end;
};
struct Binding {
    using Begin = uint16_t *(*)(int, int, int, int *);
    using End = const float *(*)(int, const float *, const float *, int, int, int, int);
    Begin begin = nullptr;
    End end = nullptr;
    void (*finish)() = nullptr;
    Binding() {
        const char *so = std::getenv("S4_HYBRID_LIB");
        if (!so || so[0] != '/')
            return;
        void *lib = dlopen(so, RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            return;
        begin = reinterpret_cast<Begin>(dlsym(lib, "s4_cont_image"));
        end = reinterpret_cast<End>(dlsym(lib, "s4_cont_score"));
        finish = reinterpret_cast<void (*)()>(dlsym(lib, "s4_cont_finish"));
    }
};
struct Exchange {
    uint16_t *stage;
    const float *result;
    int known;
    Bounds slice[64];
};
static bool run(const ggml_compute_params *p, ggml_tensor *dst, int mode) {
    auto *q = dst->src[0], *k = dst->src[1], *w = dst->src[2], *m = dst->src[3];
    if (!q || !k || !w || !m || !p->threadpool || p->use_ref || p->nth < 1 || p->nth > 64 || !p->wdata ||
        p->wsize < sizeof(Exchange) + 64 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(q) || !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) || q->ne[0] != 128 ||
        q->ne[1] != 32 || q->ne[2] < 1 || q->ne[2] > 128 || q->ne[3] != 1 || k->ne[0] != 128 ||
        k->ne[1] != 1 || k->ne[2] < 16384 || k->ne[2] > 262144 || k->ne[3] != 1 || k->nb[0] != 2 ||
        k->nb[2] < 256 || w->ne[0] != 32 || w->ne[1] != q->ne[2] || w->ne[2] != 1 || w->ne[3] != 1 ||
        dst->ne[0] != k->ne[2] || dst->ne[1] != q->ne[2] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        m->nb[0] != 2 || m->ne[0] < k->ne[2] || m->ne[1] < q->ne[2] || m->ne[2] != 1 || m->ne[3] != 1)
        return false;
    const int nt = (int)q->ne[2], nk = (int)k->ne[2];
    if (!(mode & (nt <= 6 ? 8 : 16)))
        return false;
    int id = -1, end = -1;
    if (std::sscanf(dst->name, "idx_score-%d%n", &id, &end) != 1 || end < 1 || dst->name[end])
        return false;
    const int layer = id == 2 ? 0 : id == 8 ? 1 : id == 14 ? 2 : id == 20 ? 3 : -1;
    if (layer < 0)
        return false;
    static const Binding lib;
    if (!lib.begin || !lib.end || !lib.finish)
        return false;
    Exchange *x = reinterpret_cast<Exchange *>((uintptr_t(p->wdata) + 63) & ~uintptr_t(63));
    const int ith = p->ith, nth = p->nth;
    if (!ith) {
        x->result = nullptr;
        x->stage = lib.begin(layer, nt, nk, &x->known);
    }
    ggml_barrier(p->threadpool);
    if (!x->stage) {
        ggml_barrier(p->threadpool);
        return false;
    }
    const int lo = nk * ith / nth, hi = nk * (ith + 1) / nth;
    int first = nk, last = 0;
    for (int r = lo; r < hi; r++) {
        const char *row = (const char *)k->data + size_t(r) * k->nb[2];
        uint16_t *dstrow = x->stage + size_t(r) * 128;
        if (r >= x->known || std::memcmp(dstrow, row, 256)) {
            first = std::min(first, r);
            last = r + 1;
            std::memcpy(dstrow, row, 256);
        }
    }
    x->slice[ith].begin = first;
    x->slice[ith].end = last;
    ggml_barrier(p->threadpool);
    if (!ith) {
        for (int j = 1; j < nth; j++) {
            first = std::min(first, x->slice[j].begin);
            last = std::max(last, x->slice[j].end);
        }
        x->result = lib.end(layer, (const float *)q->data, (const float *)w->data, nt, nk, first, last);
    }
    ggml_barrier(p->threadpool);
    const float *results = x->result;
    if (!results) {
        ggml_barrier(p->threadpool);
        return false;
    }
    const float *qdata = (const float *)q->data;
    for (int t = 0; t < nt; ++t) {
        const auto *mask = (const uint16_t *)((const char *)m->data + t * m->nb[1]);
        const auto *from = results + size_t(t) * nk;
        auto *to = (float *)dst->data + size_t(t) * nk;
        if (mode & 128) {
            for (int r = lo; r < hi; r++) {
                alignas(64) float key[128];
                float total = 0;
                const uint16_t *raw = (const uint16_t *)((const char *)k->data + size_t(r) * k->nb[2]);
                for (int a = 0; a < 128; a += 16)
                    _mm512_store_ps(key + a, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(raw + a))));
                for (int h = 0; h < 32; ++h) {
                    float dot;
                    ggml_vec_dot_f32(128, &dot, 0, key, 0, qdata + (t * 32 + h) * 128, 0, 1);
                    total = std::fma(dot > 0.f ? dot : 0.f, ((const float *)w->data)[t * 32 + h], total);
                }
                if (total != from[r] && mask[r] != 0xfc00)
                    GGML_ABORT("index score mismatch: layer %d, key %d", id, r);
            }
        }
        int j = lo;
        for (; j + 16 <= hi; j += 16) {
            __m512 add = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(mask + j)));
            _mm512_storeu_ps(to + j, _mm512_add_ps(_mm512_loadu_ps(from + j), add));
        }
        for (; j < hi; j++)
            to[j] = from[j] + _cvtsh_ss(mask[j]);
    }
    // Worker zero owns the mirror lock until every worker has consumed
    // its assigned columns of the shared output buffer.
    ggml_barrier(p->threadpool);
    if (!ith)
        lib.finish();
    return true;
}
} // namespace s4_cont_index
#endif
