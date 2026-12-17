#pragma once
#include <cstring>
// One worker consumes neighboring heads from the same stream. Convert a
// panel of visible keys once, then use it for all dot and value updates.
// Dots, online maxima, sink handling and final normalization keep their
// original floating-point order.
template <int Tile, int Hq, int Hv, int Dim>
static bool s4_panel_attention(const ggml_compute_params *p, ggml_tensor *dst) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
    const auto *mask = dst->src[3], *sinks = dst->src[4];
    if (!q || !k || !v || p->use_ref || !p->threadpool || p->nth < 1 || p->nth > 64 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        k->data != v->data || !ggml_are_same_shape(k, v) || !ggml_are_same_stride(k, v) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || q->ne[0] != 512 || q->ne[1] != 1 ||
        q->ne[2] != 64 || q->ne[3] < 2 || q->ne[3] > 6 || q->nb[0] != 4 || k->ne[0] != 512 || k->nb[0] != 2 ||
        k->ne[2] != 1 || k->ne[3] != q->ne[3] || k->ne[1] < 1 || k->ne[1] > 4096 || !mask ||
        mask->type != GGML_TYPE_F16 || mask->ne[0] < k->ne[1] || mask->nb[0] != 2 || mask->ne[2] != 1 ||
        mask->ne[3] != q->ne[3] ||
        (sinks && (sinks->type != GGML_TYPE_F32 || sinks->nb[0] != 4 || ggml_nelements(sinks) < 64)) ||
        dst->src[5] || dst->src[6] || dst->src[7] || dst->ne[0] != 512 || dst->ne[1] != 64 ||
        dst->ne[2] != 1 || dst->ne[3] != q->ne[3])
        return false;
    float args[3];
    memcpy(args, dst->op_params, sizeof(args));
    if (args[1] != 0.f || args[2] != 0.f)
        return false;
    // A fused update writes the destination earlier than the original path.
    // A view or custom allocator must not give it overlapping input storage.
    const uintptr_t first = (uintptr_t)dst->data, end = first + ggml_nbytes(dst);
    for (int i = 0; i < 5; i++)
        if (dst->src[i]) {
            const auto *x = dst->src[i];
            const uintptr_t start = (uintptr_t)x->data;
            if (start < end && start + ggml_nbytes(x) > first)
                return false;
        }

    static_assert(64 % Hq == 0 && 64 % Hv == 0 && (Hq % Hv == 0 || Hv % Hq == 0) && 512 % (16 * Dim) == 0);
    constexpr int D = 512;
    const int nt = (int)q->ne[3], n = (int)k->ne[1];
    const float factor = args[0];
    constexpr int group = Hq > Hv ? Hq : Hv;
    const int jobs = nt * 64 / group;
    int left = p->ith * jobs / p->nth * group, right = (p->ith + 1) * jobs / p->nth * group;
    while (left < right) {
        const int t = left / 64, head = left % 64, nh = std::min(right - left, 64 - head);
        left += nh;
        const uint16_t *m = (const uint16_t *)((const char *)mask->data + t * mask->nb[3]);
        const char *keys = (const char *)k->data + t * k->nb[3];
        const char *que = (const char *)q->data + t * q->nb[3] + head * q->nb[2];
        float *dest = (float *)((char *)dst->data + t * dst->nb[3] + head * dst->nb[1]);
        std::memset(dest, 0, nh * D * 4);
        alignas(64) float mx[64], sm[64] = {};
        for (int h = 0; h < nh; h++)
            mx[h] = -INFINITY;
        alignas(64) float panel[Tile][D], val[64][Tile], scale[64][Tile];
        int i = 0;
        while (i < n) {
            float bias[Tile];
            int nrow = 0;
            for (; i < n && nrow < Tile; ++i) {
                if (m[i] == 0xfc00)
                    continue;
                const uint16_t *row = (const uint16_t *)(keys + i * k->nb[1]);
                bias[nrow] = _cvtsh_ss(m[i]);
                for (int d = 0; d < D; d += 16)
                    _mm512_store_ps(&panel[nrow][d],
                                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + d))));
                ++nrow;
            }
            if (!nrow)
                break;
            bool changed[64] = {};
            for (int h = 0; h < nh; h += Hq) {
                const float *qs[Hq];

#pragma GCC unroll 2
                for (int a = 0; a < Hq; a++)
                    qs[a] = (const float *)(que + size_t(h + a) * q->nb[2]);
                for (int r = 0; r < nrow; r++) {
                    __m512 dot[Hq][4];

#pragma GCC unroll 2
                    for (int a = 0; a < Hq; a++)
#pragma GCC unroll 4
                        for (int j = 0; j < 4; j++)
                            dot[a][j] = _mm512_setzero_ps();

#pragma GCC unroll 8
                    for (int d = 0; d < D; d += 64) {

#pragma GCC unroll 4
                        for (int j = 0; j < 4; j++) {
                            const auto x = _mm512_load_ps(&panel[r][d + 16 * j]);

#pragma GCC unroll 2
                            for (int a = 0; a < Hq; a++)
                                dot[a][j] =
                                    _mm512_fmadd_ps(x, _mm512_loadu_ps(qs[a] + d + 16 * j), dot[a][j]);
                        }
                    }

#pragma GCC unroll 2
                    for (int a = 0; a < Hq; a++) {
                        auto u = _mm512_add_ps(dot[a][0], dot[a][1]);
                        auto v = _mm512_add_ps(dot[a][2], dot[a][3]);
                        float z = _mm512_reduce_add_ps(_mm512_add_ps(u, v)) * factor;
                        z += bias[r];
                        const int b = h + a;
                        float w = 1.f, s = 1.f;
                        if (z > mx[b]) {
                            s = expf(mx[b] - z);
                            mx[b] = z;
                            changed[b / Hv] = true;
                        } else
                            w = expf(z - mx[b]);
                        sm[b] = sm[b] * s + w;
                        val[b][r] = w;
                        scale[b][r] = s;
                    }
                }
            }
            for (int h = 0; h < nh; h += Hv) {
                for (int d = 0; d < D; d += 16 * Dim) {
                    __m512 v[Hv][Dim];

#pragma GCC unroll 2
                    for (int a = 0; a < Hv; a++)
#pragma GCC unroll 4
                        for (int j = 0; j < Dim; j++)
                            v[a][j] = _mm512_loadu_ps(dest + (h + a) * D + d + j * 16);
                    if (!changed[h / Hv]) {
                        for (int r = 0; r < nrow; r++) {
                            __m512 x[Dim];

#pragma GCC unroll 4
                            for (int j = 0; j < Dim; j++)
                                x[j] = _mm512_load_ps(&panel[r][d + j * 16]);

#pragma GCC unroll 2
                            for (int a = 0; a < Hv; a++)
#pragma GCC unroll 4
                                for (int j = 0; j < Dim; j++)
                                    v[a][j] = _mm512_fmadd_ps(x[j], _mm512_set1_ps(val[h + a][r]), v[a][j]);
                        }
                    } else {
                        for (int r = 0; r < nrow; r++) {
                            __m512 x[Dim];

#pragma GCC unroll 4
                            for (int j = 0; j < Dim; j++)
                                x[j] = _mm512_load_ps(&panel[r][d + j * 16]);

#pragma GCC unroll 2
                            for (int a = 0; a < Hv; a++)
#pragma GCC unroll 4
                                for (int j = 0; j < Dim; j++)
                                    v[a][j] = _mm512_fmadd_ps(
                                        x[j], _mm512_set1_ps(val[h + a][r]),
                                        _mm512_mul_ps(v[a][j], _mm512_set1_ps(scale[h + a][r])));
                        }
                    }

#pragma GCC unroll 2
                    for (int a = 0; a < Hv; a++)
#pragma GCC unroll 4
                        for (int j = 0; j < Dim; j++)
                            _mm512_storeu_ps(dest + (h + a) * D + d + j * 16, v[a][j]);
                }
            }
        }
        for (int h = 0; h < nh; h++) {
            if (sinks) {
                float z = ((const float *)sinks->data)[head + h], w = 1.f, s = 1.f;
                if (z > mx[h]) {
                    s = expf(mx[h] - z);
                    ggml_vec_scale_f32(D, dest + h * D, s);
                } else
                    w = expf(z - mx[h]);
                sm[h] = sm[h] * s + w;
            }
            ggml_vec_scale_f32(D, dest + h * D, sm[h] == 0.f ? 0.f : 1.f / sm[h]);
        }
    }
    return true;
}
