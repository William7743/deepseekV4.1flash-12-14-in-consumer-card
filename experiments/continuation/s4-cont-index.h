#pragma once
#include <cstdio>
#include <cmath>
// The model's first-stage top-k has already selected the permitted 8-key
// blocks. Populate only their raw scores. The original downstream mask,
// second top-k, sorted key gather and attention are left in place.
static bool s4_cont_pruned(const ggml_compute_params *p, ggml_tensor *dst) {
    auto *q = dst->src[0], *k = dst->src[1], *w = dst->src[2], *m = dst->src[3], *ids = dst->src[4];
    if (p->use_ref || !q || !k || !w || !m || !ids || !p->threadpool || p->nth < 1 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || w->type != GGML_TYPE_F32 ||
        m->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(q) || !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(ids) || q->ne[0] != 128 || q->ne[1] != 32 || q->ne[2] < 1 || q->ne[2] > 512 ||
        q->ne[3] != 1 || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[2] < 32768 || k->ne[2] > 1048576 ||
        k->ne[2] % 8 || k->ne[3] != 1 || k->nb[0] != 2 || k->nb[2] < 256 || w->ne[0] != 32 ||
        w->ne[1] != q->ne[2] || w->ne[2] != 1 || w->ne[3] != 1 || m->nb[0] != 2 || m->ne[0] < k->ne[2] ||
        m->ne[1] < q->ne[2] || m->ne[2] != 1 || m->ne[3] != 1 || dst->ne[0] != k->ne[2] ||
        dst->ne[1] != q->ne[2] || dst->ne[2] != 1 || dst->ne[3] != 1 || ids->ne[0] != 2048 ||
        ids->ne[1] != q->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1)
        return false;
    const int nt = (int)q->ne[2], nk = (int)k->ne[2];
    const int W = 4, first = (nt * 2048) * p->ith / p->nth, last = (nt * 2048) * (p->ith + 1) / p->nth;
    const int32_t *picks = (const int32_t *)ids->data;
    float *scores = (float *)dst->data;
    const int64_t size = (int64_t)nt * nk;
    const int64_t begin = size * p->ith / p->nth, end = size * (p->ith + 1) / p->nth;
    std::fill(scores + begin, scores + end, -INFINITY);
    // The block ids come directly from top-k, hence no duplicate writes.
    ggml_barrier(p->threadpool);
    for (int b = first; b < last; ++b) {
        const int t = b / 2048, block = picks[b];
        GGML_ASSERT((unsigned)block < (unsigned)(nk / 8));
        const float *queries = (const float *)q->data + size_t(t) * 4096;
        const float *weights = (const float *)w->data + t * 32;
        const uint16_t *mask = (const uint16_t *)((const char *)m->data + t * m->nb[1]);
        const int left = block * 8;
        for (int i = left; i < left + 8; i += W) {
            alignas(64) float keys[W][128];
            for (int r = 0; r < W; r++) {
                const char *row = (const char *)k->data + size_t(i + r) * k->nb[2];
                for (int j = 0; j < 8; ++j)
                    _mm512_store_ps(keys[r] + 16 * j,
                                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + 32 * j))));
            }
            float score[W] = {};
            for (int h = 0; h < 32; h++) {
                __m512 x[8];
                for (int j = 0; j < 8; ++j)
                    x[j] = _mm512_loadu_ps(queries + h * 128 + j * 16);
                for (int r = 0; r < W; ++r) {
                    __m512 z[4];
                    for (int j = 0; j < 4; j++) {
                        const __m512 a = _mm512_mul_ps(x[j], _mm512_load_ps(keys[r] + 16 * j));
                        z[j] = _mm512_fmadd_ps(x[j + 4], _mm512_load_ps(keys[r] + 16 * j + 64), a);
                    }
                    const __m512 u = _mm512_add_ps(z[0], z[2]);
                    const __m512 v = _mm512_add_ps(z[1], z[3]);
                    float dot = _mm512_reduce_add_ps(_mm512_add_ps(u, v));
                    score[r] += (dot > 0.f ? dot : 0.f) * weights[h];
                }
            }
            for (int r = 0; r < W; ++r) {
                if (s4_cont_get() & 128) {
                    float test = 0.f;
                    for (int h = 0; h < 32; ++h) {
                        float dot;
                        ggml_vec_dot_f32(128, &dot, 0, keys[r], 0, queries + h * 128, 0, 1);
                        test = std::fma(dot > 0.f ? dot : 0.f, weights[h], test);
                    }
                    GGML_ASSERT(test == score[r]);
                }
                scores[size_t(t) * nk + i + r] = score[r] + _cvtsh_ss(mask[i + r]);
            }
        }
    }
    if (!p->ith && std::getenv("S4_CONTINUATION_TRACE")) {
        static int done = 0;
        if (++done < 5 || done % 256 == 0)
            std::fprintf(stderr, "S4 continuation pruned %d of %d keys at %d query positions\n", 2048 * 8, nk,
                         nt);
    }
    return true;
}
