// Private instantiation for the projection stream.
#define s4_attach_q8 s4d_attach_q8
#include "q8.mu"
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

// Fused A -> transpose and Q8_0 -> B. Reuse one GPU stream and activation buffer.
namespace {
__global__ void s4_prepare_b(const float *a, uint8_t *packed, int t) {
    // One 32-thread subgroup owns one Q8 block in the concatenated B input.
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (group >= 256 * t)
        return;
    int token = group / 256, ch = (group / 32) % 8, block = group % 32;
    float value = a[(ch * t + token) * 1024 + 32 * block + lane];
    float mx = fabsf(value);
#pragma unroll
    for (int step = 16; step; step >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, step, 32));
    float id = mx == 0.f ? 0.f : __fdiv_rn(127.f, mx);
    ((int8_t *)packed)[group * 32 + lane] = (int8_t)__float2int_rn(value * id);
    if (lane == 0)
        ((half *)(packed + 32 * 256 * t))[group] = __float2half_rn(__fdiv_rn(mx, 127.f));
}
static s4_bridge *get_full(const void *source, int nb, int nr, int g) {
    auto &w = entries[source];
    if (!w) {
        w.reset(new dense_entry);
        w->rows = nr;
        w->source = source;
        w->w = s4d_attach_q8(source, nb, nr, g);
    }
    if (!w->w || w->w->blocks != nb || w->w->planes != g || w->rows != nr)
        std::abort();
    return w->w;
}
} // namespace
extern "C" void s4_ab(const void *a, const void *b, const void *raw, float *y, int t) {
    std::lock_guard<std::mutex> guard(dense_mutex);
    auto *wa = get_full(a, 128, 1024, 8);
    auto *wb = get_full(b, 256, 5120, 1);
    work.init();
    int n = t * 128 * 8;
    const uint8_t *x = (const uint8_t *)raw;
    for (int i = 0; i < n; i++) {
        memcpy(work.hx + 32 * i, x + i * 34 + 2, 32);
        memcpy(work.hx + n * 32 + 2 * i, x + i * 34, 2);
    }
    const int words = (n * 34 + 3) / 4;
    auto st = work.st;
    auto *tmp = (float *)(work.gx + 1024 * 1024);
    s4mm::mm_stage<<<(words + 127) / 128, 128, 0, st>>>((const uint32_t *)work.mxh, (uint32_t *)work.gx, words);
    s4mm::run<16, 128, 8>(work, wa, t, tmp);
    s4_prepare_b<<<64 * t, 128, 0, st>>>(tmp, work.gx, t);
    s4mm::run<16, 256, 8>(work, wb, t, work.gy);
    CK(musaGetLastError());
    CK(musaStreamSynchronize(st));
    memcpy(y, work.hy, 5120 * t * sizeof(float));
    static int cnt = 0;
    if (++cnt == 1 || cnt % 1000 == 0)
        fprintf(stderr, "S4 AB chain calls %d T%d\n", cnt, t);
}

// Shared projections run after input normalization, during router and MoE work.
// Nothing consumes a GGML destination before its ordinary lifetime starts.
namespace {
struct SharedFlight {
    std::unordered_map<const void *, std::unique_ptr<dense_entry>> weights;
    s4mm::Scratch scratch;
    std::mutex lock;
    unsigned launches = 0;
    bool pending = false;
    int batch = 0;
    float *copy(int i) { return scratch.hy + 4608 * i; }
    void clear() {
        std::lock_guard<std::mutex> g(lock);
        if (scratch.st)
            CK(musaStreamSynchronize(scratch.st));
        weights.clear();
        scratch.reset();
        pending = false;
    }
};
SharedFlight flight;
} // namespace
extern "C" void s4_shared_submit(const void *gate, const void *up, const void *acts, int t) {
    std::unique_lock<std::mutex> g(flight.lock);
    if (t < 1 || t > 6 || flight.pending)
        std::abort();
    flight.scratch.init();
    auto &w = flight.weights[gate];
    if (!w) {
        const size_t n = size_t(2304) * 160 * 34;
        std::vector<uint8_t> pair(2 * n);
        memcpy(pair.data(), gate, n);
        memcpy(pair.data() + n, up, n);
        w.reset(new dense_entry);
        w->source = up;
        w->rows = 4608;
        w->w = s4d_attach_q8(pair.data(), 160, 4608, 1);
    }
    if (!w->w || w->source != up)
        std::abort();
    auto &a = flight.scratch;
    const auto *data = (const uint8_t *)acts;
    const int blocks = 160 * t;
    for (int i = 0; i < blocks; i++) {
        memcpy(a.hx + 32 * i, data + 34 * i + 2, 32);
        memcpy(a.hx + 32 * blocks + 2 * i, data + 34 * i, 2);
    }
    const int words = blocks * 34 / 4;
    s4mm::mm_stage<<<(words + 127) / 128, 128, 0, a.st>>>((const uint32_t *)a.mxh, (uint32_t *)a.gx, words);
    s4mm::run<16, 160, 8>(a, w->w, t, a.gy);
    CK(musaGetLastError());
    flight.pending = true;
    flight.batch = t;
    if (++flight.launches == 1 || flight.launches % 1000 == 0)
        fprintf(stderr, "S4 eager shared %d, T%d\n", flight.launches, t);
    g.release();
}
extern "C" void s4_shared_done(void *gate, void *up, int verify) {
    std::unique_lock<std::mutex> g(flight.lock, std::adopt_lock);
    if (!flight.pending)
        std::abort();
    CK(musaStreamSynchronize(flight.scratch.st));
    if (gate && up) {
        for (int j = 0; j < flight.batch; j++) {
            float *v = flight.copy(j);
            float *dest[2] = {(float *)gate + 2304 * j, (float *)up + 2304 * j};
            for (int z = 0; z < 2; z++) {
                auto *from = v + 2304 * z;
                if (verify) {
                    for (int u = 0; u < 2304; u++)
                        if (dest[z][u] != from[u]) {
                            fprintf(stderr, "S4 eager shared mismatch %d/%d/%d %f vs %f\n", z, j, u, from[u],
                                    dest[z][u]);
                            std::abort();
                        }
                } else
                    memcpy(dest[z], from, 2304 * sizeof(float));
            }
        }
    }
    flight.pending = false;
}
extern "C" void s4_shared_reset() { flight.clear(); }
