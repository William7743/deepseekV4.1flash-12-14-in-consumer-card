static bool s4_cont_can_pack(const struct ggml_cgraph *g, int a, const struct ggml_compute_params *p) {
    if (p->use_ref || a + 1 >= g->n_nodes || !g->use_counts || ggml_node_get_use_count(g, a) != 1)
        return false;
    const struct ggml_tensor *mid = g->nodes[a], *out = g->nodes[a + 1];
    if (mid->op != GGML_OP_CONT || out->op != GGML_OP_CONCAT || out->src[1] != mid ||
        !(out->flags & GGML_TENSOR_FLAG_COMPUTE) || mid->flags & GGML_TENSOR_FLAG_OUTPUT ||
        mid->type != GGML_TYPE_F16 || out->type != GGML_TYPE_F16 || !ggml_is_contiguous(mid) ||
        !ggml_is_contiguous(out) || ggml_get_op_params_i32(out, 0) != 2 || !mid->src[0] || !out->src[0])
        return false;
    const struct ggml_tensor *x = mid->src[0], *w = out->src[0];
    if (strncmp(mid->name, "comp_k-", 7) || !ggml_are_same_shape(x, mid) || x->type != GGML_TYPE_F16 ||
        w->type != GGML_TYPE_F16 || x->ne[0] != 512 || x->ne[1] != 1 || x->ne[3] != 1 || x->ne[2] < 512 ||
        x->ne[2] > (1 << 20) || x->nb[0] != 2 || x->nb[2] < 1024 || w->ne[0] != 512 || w->ne[1] != 1 ||
        w->ne[3] != 1 || w->ne[2] < 1 || w->ne[2] > 65536 || w->nb[0] != 2 || w->nb[2] < 1024 ||
        out->ne[2] != w->ne[2] + x->ne[2] || out->ne[0] != 512 || out->ne[1] != 1 || out->ne[3] != 1)
        return false;
    const uintptr_t dst = (uintptr_t)out->data;
    const uintptr_t hi = dst + ggml_nbytes(out);
    if (((uintptr_t)x->data < hi && (uintptr_t)x->data + ggml_nbytes(x) > dst) ||
        ((uintptr_t)w->data < hi && (uintptr_t)w->data + ggml_nbytes(w) > dst))
        return false;
    return true;
}
static void s4_cont_pack(const struct ggml_compute_params *p, struct ggml_tensor *y) {
    const struct ggml_tensor *srcs[2] = {y->src[0], y->src[1]->src[0]};
    uint8_t *out = (uint8_t *)y->data;
    for (int j = 0; j < 2; ++j) {
        const struct ggml_tensor *a = srcs[j];
        const int n = (int)a->ne[2];
        const int l = n * p->ith / p->nth, r = n * (p->ith + 1) / p->nth;
        if (a->nb[2] == 1024)
            memcpy(out + l * 1024, (const unsigned char *)a->data + l * 1024, (r - l) * 1024);
        else
            for (int i = l; i < r; ++i)
                memcpy(out + i * 1024, (const unsigned char *)a->data + (size_t)i * a->nb[2], 1024);
        if (s4_cont_get() & 128) {
            for (int i = l; i < r; ++i)
                GGML_ASSERT(
                    !memcmp(out + i * 1024, (const unsigned char *)a->data + (size_t)i * a->nb[2], 1024));
        }
        out += n * 1024;
    }
    if (!p->ith && getenv("S4_CONTINUATION_TRACE")) {
        static int count = 0;
        if (++count < 5 || count % 256 == 0)
            fprintf(stderr, "S4 continuation packed %ld rows\n", (long)y->ne[2]);
    }
}
