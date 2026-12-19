// DeepSeek 4.1 inference only, before allocating graph buffers. No change to
// the model API. Keep the original dependency order within both subsequences.
#pragma once
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>

static bool s68_short_graph(const llama_ubatch & u) {
    const char * flag = std::getenv("S4_ROUTE68");
    if (!flag || std::strcmp(flag, "1") || u.n_tokens < 1 || u.n_tokens > 6 ||
        !u.pos || !u.token || u.embd || u.n_seqs_unq != 1) {
        return false;
    }
    for (uint32_t i = 0; i < (uint32_t) u.n_tokens; ++i)
        if (u.pos[i] < 0 || u.pos[i] >= 4096) return false;
    return true;
}

static void s68_order(ggml_cgraph * gf, int first, int mid, bool enabled, int il,
                      int width, ggml_tensor * mix_weight, ggml_tensor * gate_weight) {
    if (!enabled || first >= mid || mid - first > 128) return;
    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    int mix = -1, top = -1, gate = -1;
    for (int i = first; i < mid; ++i) {
        const auto * x = nodes[i];
        if (x->op == GGML_OP_MUL_MAT && x->src[0] == mix_weight) mix = i;
    }
    const int stop = std::min(ggml_graph_n_nodes(gf), mid + 96);
    for (int i = mid; i < stop; ++i) {
        const auto * x = nodes[i];
        if (x->op == GGML_OP_MUL_MAT_ID) {
            if (x->src[0] == gate_weight) gate = i;
            break;
        }
        if (x->op == GGML_OP_ARGSORT || x->op == GGML_OP_TOP_K) top = i;
        // Reject a crossing edge, including a view of any deferred value.
        for (int j = first; j < mid; ++j) {
            if (x->view_src == nodes[j]) return;
            for (int k = 0; k < GGML_MAX_SRC; ++k)
                if (x->src[k] == nodes[j]) return;
        }
    }
    if (mix < first || top < mid || gate <= top) return;
    // In the pinned ggml graph, use counts are keyed by tensor identity.
    // The graph is still being built, with no scheduled subgraphs or slots.
    std::rotate(nodes + first, nodes + mid, nodes + gate);
    if (il == 0 && std::getenv("S4_ROUTE68_CHECK")) {
        std::fprintf(stderr, "ROUTE68 width=%d before=%d after=%d mix=%d gate=%d\n",
                     width, top, top-(mid-first), mix+(gate-mid), gate);
    }
}
