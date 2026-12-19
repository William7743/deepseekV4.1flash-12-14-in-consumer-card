// Included after the ordinary ring, hybrid, s35 and native AIO definitions.
#pragma once
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
typedef int (*e68_query_t)(int, const void *, const int *, int, int *);
static e68_query_t e68_query;

static void e68_drain(void) {
    if (!e68.gate) return;
    GGML_ASSERT(e20io.epoch == e68.epoch && e20io.layer == e68.layer);
    while (atomic_load_explicit(&s52.active, memory_order_acquire)) {
        s52_collect(NULL, NULL);
    }
    e68.gate = NULL;
    ++e68_stats.fallback;
}

static void e68_prepare(const struct ggml_cgraph *cg, int here, const struct ggml_compute_params *params) {
    const struct ggml_tensor * const ids = cg->nodes[here]->src[1];
    if (e68.gate || !s52.enabled || !e20io.have_long || !e20io.is_short ||
        !e20io.is_short() || !getenv("E35_CHAIN") || !getenv("S4_DECODE") ||
        !getenv("E20_AHEAD") || !getenv("E20_EARLY_WORK") || !ids->data ||
        ids->ne[1] < 1 || ids->ne[1] > 6 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != 4 || ids->nb[1] < 24) return;
    ++e68_stats.lookups;
    int gate_at = -1;
    bool mix = false;
    for (int j = here+1; j < cg->n_nodes && j-here <= 96; ++j) {
        const struct ggml_tensor *x = cg->nodes[j];
        if (x->op == GGML_OP_MUL_MAT_ID) { gate_at = j; break; }
        if (x->op == GGML_OP_MUL_MAT && x->src[0] && strstr(x->src[0]->name,".hc_ffn_fn.weight"))
            mix = true;
    }
    if (gate_at < 0 || gate_at+3 >= cg->n_nodes || !mix) return;
    const struct ggml_tensor *gate = cg->nodes[gate_at], *up = cg->nodes[gate_at+1];
    if (gate->src[2] != ids || !s4_tc_joint_ok(params,gate,up) ||
        !s35_pattern(cg,gate_at)) return;
    const struct ggml_tensor *down = cg->nodes[gate_at+3]->src[0];
    int l = -1;
    if (sscanf(gate->src[0]->name, "blk.%d.", &l) != 1 || l < 0 || l >= 40) return;
    if (!e68_query) {
        const char *file = getenv("S4_HYBRID_LIB");
        if (!file) return;
        void *lib = dlopen(file,RTLD_NOW | RTLD_NOLOAD);
        if (!lib) return;
        void *fn = dlsym(lib,"s68_cpu_only");
        memcpy(&e68_query,&fn,sizeof(fn));
        dlclose(lib);
        if (!e68_query) return;
    }
    ++e68_stats.matched;
    int order[36], count = 0, cold[36];
    unsigned char present[384] = {0};
    for (int j = 0; j < 6*ids->ne[1]; ++j) {
        int32_t e;
        memcpy(&e, (const char *)ids->data+(j/6)*ids->nb[1]+(j%6)*4, 4);
        if ((unsigned)e >= 384) return;
        if (!present[e]) { present[e] = 1; order[count++] = e; }
    }
    const int n = e68_query(l,gate->src[0]->data,order,count,cold);
    if (!e68_choose(&e68,order,count,cold,n)) return;
    GGML_ASSERT(atomic_load(&s52.active) == 0);
    e20_preflight(l, (int) ids->ne[1], gate->src[0]->data, up->src[0]->data, down->data);
    if (!e20io.direct) return;
    e68.gate = gate;
    e68.layer = l;
    e68.epoch = e20io.epoch;
    // Resolve all current hits before the first cold allocation.
    for (int i=0; i<count; ++i) for (int k=0; k<3; ++k) {
        const int key = 3*(l*384+order[i])+k;
        const int loc = e20io.owner[key]-1;
        if (loc >= 0) {
            GGML_ASSERT(e20io.slot[loc].key == key);
            e20io.slot[loc].epoch = e20io.epoch;
        }
    }
    ++e68_stats.plans;
}

static void e68_issue(const struct ggml_cgraph *cg, int j, const struct ggml_compute_params *params) {
    // One cooperative phase. The normal post-node barrier ends the issue phase.
    if (!params->ith) e68_prepare(cg,j,params);
    ggml_barrier(params->threadpool);
    if (!e68.gate) return;
    for (int a=params->ith; a<e68.n*3; a+=params->nth) {
        const int e=e68.groups[a/3];
        s52_tag = e68_count+a;
        e68.result[a] = e20_get(e,a%3);
        s52_tag = -1;
    }
}

static bool e68_reuse(const struct ggml_tensor *gate, int layer, const void *up, const void *down) {
    if (!e68.gate) return false;
    if (e68.gate != gate || e68.epoch != e20io.epoch || layer != e68.layer ||
        e20io.origin[0] != gate->src[0]->data || e20io.origin[1] != up || e20io.origin[2] != down) {
        e68_drain();
        return false;
    }
    // This is immediately before ordinary placement, after the independent work.
    const long long now=e25_us();
    const int in_flight=atomic_load(&s52.active);
    int pending = 0;
    for (int a=0; a<3*e68.n; ++a) {
        if (!e68.result[a]) {
            const struct s52_read *r = &s52.entries[e68_count+a];
            GGML_ASSERT(atomic_load(&r->ready) == e68.epoch && r->issued68 <= now);
            e68_stats.lead_us += now - r->issued68;
            ++pending;
        }
    }
    GGML_ASSERT(pending == in_flight);
    e68_stats.submitted += pending;
    e68_stats.windows += pending > 0;
    return true;
}

static void e68_bind(int chain) {
    if (!e68.gate) return;
    if (!chain) { e68_drain(); return; }
    int groups[36];
    for (int i = 0; i < s35.count; ++i) groups[i] = s35.groups[i].expert;
    if (!e68_attach(&e68,groups,s35.count)) e68_drain();
}
#endif
