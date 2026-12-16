#if defined(__AVX512F__)
static bool s4_hc_post_f32(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    const struct ggml_tensor *x = dst->src[0], *r = dst->src[1], *p = dst->src[2], *m = dst->src[3];
    if (!x || !r || !p || !m || params->use_ref || !getenv("S4_HC") || x->type != GGML_TYPE_F32 ||
        r->type != GGML_TYPE_F32 || p->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || x->nb[0] != 4 || r->nb[0] != 4 || dst->nb[0] != 4 || r->ne[1] != 4 ||
        m->ne[0] != 4 || m->ne[1] != 4 || p->ne[0] != 4 || dst->ne[0] != x->ne[0] || dst->ne[1] != 4 ||
        dst->ne[2] != x->ne[1] || r->ne[0] != x->ne[0] || r->ne[2] != x->ne[1] || m->ne[2] != x->ne[1] ||
        p->ne[1] != x->ne[1] || x->ne[0] % 16 != 0 || x->ne[1] > 6 || dst->ne[3] != 1)
        return false;
    const int tiles = x->ne[0] / 16;
    const int first = tiles * params->ith / params->nth;
    const int end = tiles * (params->ith + 1) / params->nth;
    for (int t = 0; t < x->ne[1]; ++t) {
        for (int j = 0; j < 4; ++j) {
            const __m512 pp =
                _mm512_set1_ps(*(const float *)((const char *)p->data + t * p->nb[1] + j * p->nb[0]));
            __m512 cv[4];
            for (int k = 0; k < 4; k++)
                cv[k] = _mm512_set1_ps(
                    *(const float *)((const char *)m->data + t * m->nb[2] + k * m->nb[1] + j * m->nb[0]));
            const float *xt = (const float *)((const char *)x->data + t * x->nb[1]);
            const char *rt = (const char *)r->data + t * r->nb[2];
            float *yt = (float *)((char *)dst->data + t * dst->nb[2] + j * dst->nb[1]);
            for (int i = first * 16; i < end * 16; i += 16) {
                __m512 v = _mm512_mul_ps(_mm512_loadu_ps(xt + i), pp);
                for (int k = 0; k < 4; k++)
                    v = _mm512_fmadd_ps(_mm512_loadu_ps(rt + k * r->nb[1] + 4 * i), cv[k], v);
                _mm512_storeu_ps(yt + i, v);
            }
        }
    }
    return true;
}
#endif
