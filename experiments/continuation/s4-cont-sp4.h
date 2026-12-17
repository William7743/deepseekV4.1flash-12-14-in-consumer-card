#pragma once
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include <memory>
// Each query sees the same K=V rows on all its heads. Preserve the original
// absolute 64-column softmax tiles, including the position of masked entries.
// Pack only the visible rows for the two FP32 products.
namespace s4_cont_sp4 {
constexpr int D = 512, H = 64, V = 640;
struct alignas(64) Work {
    float qt[D][H], rows[V][D], scores[V][H], scale[V][H];
    uint64_t bits[V];
    int start[V + 1];
    unsigned char changed[H / 4][V];
};
// Heads share visibility. Use a vector of heads per live key, skipping the
// exponentials for -inf entries. Keep the locations in each original group
// of 16 for the reference AVX-512 reduction. Its four partial sums are
// accumulated in double precision, then added to the previous FP32 sum.
static inline __m512 part_sum(const Work &w, int h, uint16_t mask, int &pos) {
    if (!mask)
        return _mm512_setzero_ps();
    if ((mask & (mask - 1)) == 0)
        return _mm512_load_ps(&w.scores[pos++][h]);
    if (__builtin_popcount(mask) == 2) {
        const __m512 a = _mm512_load_ps(&w.scores[pos][h]);
        const __m512 b = _mm512_load_ps(&w.scores[pos + 1][h]);
        pos += 2;
        return _mm512_add_ps(a, b);
    }
    __m512 p[16];
    if (mask == 0xffff) {
        for (int k = 0; k < 16; k++)
            p[k] = _mm512_load_ps(&w.scores[pos + k][h]);
        pos += 16;
    } else {
        for (int k = 0; k < 16; k++)
            p[k] = _mm512_setzero_ps();
        for (unsigned bits = mask; bits; bits &= bits - 1)
            p[__builtin_ctz(bits)] = _mm512_load_ps(&w.scores[pos++][h]);
    }
    for (int k = 0; k < 8; k++)
        p[k] = _mm512_add_ps(p[k], p[k + 8]);
    for (int k = 0; k < 4; k++)
        p[k] = _mm512_add_ps(p[k], p[k + 4]);
    p[0] = _mm512_add_ps(p[0], p[2]);
    p[1] = _mm512_add_ps(p[1], p[3]);
    return _mm512_add_ps(p[0], p[1]);
}
static void head_softmax(Work &w, int nt, float scale, float *M, float *S) {
    const __m512 factor = _mm512_set1_ps(scale);
    for (int g = 0; g < H / 4; g++)
        memset(w.changed[g], 0, nt);
    for (int h = 0; h < H; h += 16) {
        __m512 maximum = _mm512_set1_ps(-INFINITY);
        __m512 sum = _mm512_setzero_ps();
        for (int t = 0; t < nt; t++) {
            int begin = w.start[t], end = w.start[t + 1];
            __m512 m = _mm512_set1_ps(-INFINITY);
            for (int k = begin; k < end; k++) {
                __m512 x = _mm512_mul_ps(_mm512_load_ps(&w.scores[k][h]), factor);
                m = _mm512_max_ps(m, x);
                _mm512_store_ps(&w.scores[k][h], x);
            }
            unsigned higher = _mm512_cmp_ps_mask(m, maximum, _CMP_GT_OQ);
            if (higher) {
                alignas(64) float delta[16], ms[16];
                _mm512_store_ps(delta, _mm512_sub_ps(maximum, m));
                _mm512_store_ps(ms, _mm512_set1_ps(1.f));
                for (unsigned bits = higher; bits; bits &= bits - 1) {
                    const int j = __builtin_ctz(bits);
                    w.changed[(h + j) / 4][t] = 1;
                    ms[j] = expf(delta[j]);
                }
                const __m512 ratios = _mm512_load_ps(ms);
                _mm512_store_ps(&w.scale[t][h], ratios);
                sum = _mm512_mul_ps(sum, ratios);
                maximum = _mm512_mask_mov_ps(maximum, higher, m);
            }
            for (int k = begin; k < end; k++) {
                __m512 x = _mm512_sub_ps(_mm512_load_ps(&w.scores[k][h]), maximum);
                _mm512_store_ps(&w.scores[k][h], ggml_v_expf(x));
            }
            if (end == begin + 1) {
                sum = _mm512_add_ps(sum, _mm512_load_ps(&w.scores[begin][h]));
                continue;
            }
            __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
            int pos = begin;
            for (int j = 0; j < 64; j += 16) {
                const auto live = uint16_t(w.bits[t] >> j);
                if (!live)
                    continue;
                const __m512 v = part_sum(w, h, live, pos);
                lo = _mm512_add_pd(lo, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                hi = _mm512_add_pd(hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
            }
            lo = _mm512_add_pd(lo, _mm512_cvtps_pd(_mm512_castps512_ps256(sum)));
            hi = _mm512_add_pd(hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(sum, 1)));
            sum = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi), 1);
        }
        _mm512_store_ps(M + h, maximum);
        _mm512_store_ps(S + h, sum);
    }
}
static void values(const Work &w, float *dst, int n) {
    for (int h = 0; h < H; h += 4) {
        // Merge adjacent tiles only for the value pass and only until one
        // of these heads needs to rescale its existing accumulator.
        int marks[V + 1], count = 0;
        marks[count++] = 0;
        for (int t = 1; t < n; t++)
            if (w.changed[h / 4][t])
                marks[count++] = t;
        marks[count] = n;
        for (int d = 0; d < D; d += 64) {
            __m512 a[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    a[i][j] = _mm512_setzero_ps();
            for (int r = 0; r < count; r++) {
                const int t = marks[r];
                if (r) {
                    for (int i = 0; i < 4; i++) {
                        __m512 ms = _mm512_set1_ps(w.scale[t][h + i]);
                        for (int j = 0; j < 4; j++)
                            a[i][j] = _mm512_mul_ps(a[i][j], ms);
                    }
                }
                const int end = w.start[marks[r + 1]];
                for (int k = w.start[t]; k < end; k++) {
                    __m512 x[4];
                    for (int j = 0; j < 4; j++)
                        x[j] = _mm512_load_ps(&w.rows[k][d + j * 16]);
                    for (int i = 0; i < 4; i++) {
                        const __m512 p = _mm512_set1_ps(w.scores[k][h + i]);
                        for (int j = 0; j < 4; j++)
                            a[i][j] = _mm512_fmadd_ps(x[j], p, a[i][j]);
                    }
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    _mm512_storeu_ps(dst + (h + i) * D + d + j * 16, a[i][j]);
        }
    }
}
// A long dense mask or a different layout uses the original kernel.
static bool eligible(const ggml_compute_params *p, const ggml_tensor *dst) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *m = dst->src[3], *s = dst->src[4];
    if (!q || !k || !v || !m || p->use_ref || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 ||
        v->type != GGML_TYPE_F16 || k->data != v->data || !ggml_are_same_shape(k, v) ||
        !ggml_are_same_stride(k, v) || q->ne[0] != D || q->ne[1] < 64 || q->ne[2] != H || q->ne[3] != 1 ||
        q->nb[0] != 4 || k->ne[0] != D || k->nb[0] != 2 || k->ne[2] != 1 || k->ne[3] != 1 || k->ne[1] <= 0 ||
        k->ne[1] > (1 << 22) || m->type != GGML_TYPE_F16 || m->ne[0] < k->ne[1] || m->ne[1] != q->ne[1] ||
        m->nb[0] != 2 || m->ne[2] != 1 || m->ne[3] != 1 ||
        (s && (s->type != GGML_TYPE_F32 || s->nb[0] != 4 || ggml_nelements(s) < H)) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != D || dst->ne[1] != H ||
        dst->ne[2] != q->ne[1] || dst->ne[3] != 1 || dst->src[5] || dst->src[6] || dst->src[7])
        return false;
    float op[3];
    memcpy(op, dst->op_params, sizeof(op));
    return op[1] == 0.f && op[2] == 0.f && ggml_fa_tile_config::KV == 64 && ggml_fa_tile_config::Q == 64;
}
// Validate by query before writing the graph result. One unexpected row
// sends the entire graph to the normal tiled kernel, at its full tile width.
static inline uint32_t live_mask(const uint16_t *src, int count, bool &ok) {
    const uint32_t active = count >= 32 ? 0xffffffffu : (1u << count) - 1;
    const __m512i v = _mm512_maskz_loadu_epi16(active, src);
    const uint32_t hidden = _mm512_cmpeq_epi16_mask(v, _mm512_set1_epi16((short)0xfc00u));
    const uint32_t live = _mm512_cmpeq_epi16_mask(v, _mm512_setzero_si512());
    if ((hidden | live) != 0xffffffffu)
        ok = false;
    return active & live;
}
static bool masks_fit(const ggml_compute_params *p, const ggml_tensor *dst) {
    const auto *q = dst->src[0], *k = dst->src[1], *m = dst->src[3];
    const int nk = (int)k->ne[1];
    const bool shared = p->threadpool && p->nth > 1;
    bool ok = true;
    for (int row = shared ? p->ith : 0; row < q->ne[1] && ok; row += shared ? p->nth : 1) {
        const uint16_t *mask = (const uint16_t *)((const char *)m->data + row * m->nb[1]);
        int count = 0;
        for (int i = 0; i < nk; i += 32)
            count += __builtin_popcount(live_mask(mask + i, nk - i, ok));
        if (count > V || !count)
            ok = false;
    }
    if (!shared)
        return ok;
    if (!p->wdata || p->wsize < size_t(p->nth))
        return false;
    auto *flags = (unsigned char *)p->wdata;
    flags[p->ith] = ok;
    ggml_barrier(p->threadpool);
    for (int i = 0; i < p->nth; i++)
        if (!flags[i])
            ok = false;
    ggml_barrier(p->threadpool);
    return ok;
}
static bool run(const ggml_compute_params *p, ggml_tensor *dst) {
    if (!eligible(p, dst) || !masks_fit(p, dst))
        return false;
    const auto *q = dst->src[0], *k = dst->src[1], *m = dst->src[3], *sinks = dst->src[4];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    static thread_local std::unique_ptr<Work> buf;
    if (!buf)
        buf.reset(new Work);
    Work &w = *buf;
    const int nk = (int)k->ne[1];
    for (int row = p->ith; row < q->ne[1]; row += p->nth) {
        float *out = (float *)dst->data + row * H * D;
        const uint16_t *masks = (const uint16_t *)((const char *)m->data + row * m->nb[1]);
        int nt = 0, nv = 0;
        for (int b = 0; b < nk; b += 64) {
            const int len = std::min(64, nk - b);
            bool valid = true;
            uint64_t bits = live_mask(masks + b, len, valid);
            if (len > 32)
                bits |= uint64_t(live_mask(masks + b + 32, len - 32, valid)) << 32;
            if (!bits)
                continue;
            GGML_ASSERT(valid && nv + __builtin_popcountll(bits) <= V);
            w.bits[nt] = bits;
            w.start[nt] = nv;
            for (uint64_t x = bits; x; x &= x - 1) {
                int id = b + __builtin_ctzll(x);
                const uint16_t *key = (const uint16_t *)((const char *)k->data + id * k->nb[1]);
                for (int d = 0; d < D; d += 16)
                    _mm512_store_ps(&w.rows[nv][d],
                                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(key + d))));
                nv++;
            }
            nt++;
        }
        w.start[nt] = nv;
        for (int d0 = 0; d0 < D; d0 += 16)
            for (int h = 0; h < H; h++) {
                const float *x = (const float *)((const char *)q->data + row * q->nb[1] + h * q->nb[2]);
                for (int d = d0; d < d0 + 16; d++)
                    w.qt[d][h] = x[d];
            }
        memset(w.scores, 0, nv * H * sizeof(float));
        simd_gemm(&w.scores[0][0], &w.rows[0][0], &w.qt[0][0], nv, D, H);
        alignas(64) float M[H], S[H];
        head_softmax(w, nt, scale, M, S);
        values(w, out, nt);
        for (int h = 0; h < H; h++) {
            if (sinks) {
                float s = ((const float *)sinks->data)[h], ms = 1.f, vs = 1.f;
                if (s > M[h]) {
                    ms = expf(M[h] - s);
                    ggml_vec_scale_f32(D, out + h * D, ms);
                } else
                    vs = expf(s - M[h]);
                S[h] = S[h] * ms + vs;
            }
            ggml_vec_scale_f32(D, out + h * D, S[h] == 0.f ? 0.f : 1.f / S[h]);
        }
    }
    return true;
}
} // namespace s4_cont_sp4
#endif
