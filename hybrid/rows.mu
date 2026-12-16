// Reuse the tested bridge kernel. Give this copy private entry points.
#define s4_attach_q8 s4d_attach_q8
#define stage_x s4d_stage_x
#define packed8 s4d_packed8
#define dot s4d_dot
#include "../bridge/q8.mu"
#undef dot
#undef packed8
#undef stage_x
#undef s4_attach_q8
// Stage the first rows on the GPU. Other rows continue on AVX-512.
#include <unordered_map>
#include <array>
#include <memory>
namespace {
struct dense_entry {
    s4_bridge *w = nullptr;
    const void *source = nullptr;
    int rows = 0;
    ~dense_entry() {
        if (w)
            w->release(w);
    }
};
std::unordered_map<const void *, std::unique_ptr<dense_entry>> entries;
std::mutex dense_mutex;
std::vector<float> host_y;
int calls = 0;
} // namespace
extern "C" void s4_dense_rows(const void *raw, const void *x, void *dst, int blocks, int rows, int total,
                              int planes, int t, size_t stride1, size_t stride2, int compare) {
    std::lock_guard<std::mutex> guard(dense_mutex);
    auto &state = entries[raw];
    if (!state) {
        std::vector<uint8_t> part(size_t(rows) * planes * blocks * 34);
        for (int g = 0; g < planes; ++g) {
            memcpy(part.data() + size_t(g) * rows * blocks * 34,
                   (const uint8_t *)raw + size_t(g) * total * blocks * 34, size_t(rows) * blocks * 34);
        }
        state.reset(new dense_entry);
        state->rows = rows;
        state->source = raw;
        state->w = s4d_attach_q8(part.data(), blocks, rows, planes);
        if (!state->w) {
            fprintf(stderr, "S4 partial failure rows=%d blocks=%d g=%d\n", rows, blocks, planes);
            std::abort();
        }
    }
    if (state->rows != rows || state->w->planes != planes || state->w->blocks != blocks)
        std::abort();
    host_y.resize(size_t(rows) * planes * t);
    state->w->forward(state->w, x, host_y.data(), t);
    double err = 0, den = 0;
    for (int g = 0; g < planes; ++g) {
        for (int u = 0; u < t; ++u) {
            auto *out = (float *)((uint8_t *)dst + g * stride2 + u * stride1);
            auto *y = host_y.data() + (g * t + u) * rows;
            if (!compare)
                memcpy(out, y, size_t(rows) * 4);
            else
                for (int k = 0; k < rows; k++) {
                    double d = double(out[k]) - y[k];
                    err += d * d;
                    den += double(out[k]) * out[k];
                }
        }
    }
    static double peak = 0;
    if (compare) {
        double rel = sqrt(err / (den + 1e-30));
        if (!std::isfinite(rel) || rel > 0.0002) {
            fprintf(stderr, "S4 partial validation failure err=%g\n", rel);
            std::abort();
        }
        peak = std::max(peak, rel);
    }
    ++calls;
    if (getenv("S4_ROWS_VERBOSE") && (calls <= 3 || calls % 600 == 0))
        fprintf(stderr, "S4 partial %d calls %zu weights %d/%d rows in %d, test=%d max_rel=%g\n", calls,
                entries.size(), rows, total, blocks * 32, compare, peak);
}

// Called by the target model owner after request workers have drained.
extern "C" void s4_release_rows() {
    std::lock_guard<std::mutex> guard(dense_mutex);
    entries.clear();
    host_y.clear();
    work.reset();
}
