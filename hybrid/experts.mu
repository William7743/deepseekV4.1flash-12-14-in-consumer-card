#include "q2.cuh"
#include "s4-hybrid.h"

#include <memory>
#include <mutex>
#include <string>
#include <limits>
#include <fstream>
#include <stdexcept>
#include <array>
#include <cstring>
#include <unordered_set>
namespace {
constexpr int bytes = nPer * 84 / 4, L = 40, E = 384;
constexpr int max_slots = 3700;
constexpr int max_batch = 3072;
static_assert(int64_t(max_slots) * 3 * nPer < INT32_MAX, "execute without address wrapping");
struct Record {
    int slot = -1;
    unsigned char resident = 0;
    unsigned short visits = 0;
};
int option(const char *name, int fallback) {
    auto p = getenv(name);
    return p ? atoi(p) : fallback;
}
struct Resources {
    Q2 *weights = nullptr;
    A *xin = nullptr, *dx = nullptr, *mx = nullptr;
    float *out = nullptr, *dout = nullptr;

    musaStream_t st = nullptr;
    bool active = true, stat = false, shadow = false, planned = false;
    int capacity = 0, live = 0, min_visits = 2, cap = 50;
    Record slots[L][E];
    const void *keys[L][3] = {};
    uint64_t seen = 0, eligible = 0, used = 0, uploads = 0, launches = 0, checked = 0;
    double peak = 0;
    int order[max_batch], n = 0, width = 0;
    std::mutex mutex;
    s4_pages pages{};
    static constexpr int ring = 2, npages = 64;
    unsigned char *staging[ring] = {};
    musaEvent_t signal[ring] = {};
    bool queued[ring] = {};
    int cursor = 0;
    bool grouped = true;
    int seed = 0, seed_min = 128;
    bool initialized_layer[L] = {};
    Route routes[max_batch];
    void prepare_page(const unsigned char *w, int slot) {
        if (!pages.count) {
            if (queued[cursor])
                CK(musaEventSynchronize(signal[cursor]));
            pages.stage = staging[cursor];
            pages.bytes = bytes;
        }
        int i = pages.count++;
        pages.src[i] = w;
        pages.slot[i] = slot;
    }
    void retire_pages() {
        if (!pages.count)
            return;
        for (int i = 0; i < pages.count; i++) {
            CK(musaMemcpyAsync(weights + size_t(pages.slot[i]) * (nPer / 4), pages.stage + size_t(i) * bytes,
                               bytes, musaMemcpyHostToDevice, st));
            uploads++;
        }
        CK(musaEventRecord(signal[cursor], st));
        queued[cursor] = true;
        cursor = (cursor + 1) % ring;
        pages.count = 0;
    }
    void init() {
        if (st || !active)
            return;
        capacity = std::clamp(option("S4_SPLIT_SLOTS", 2700), 0, max_slots);
        cap = std::clamp(option("S4_SPLIT_PERCENT", 50), 0, 100);
        min_visits = std::clamp(option("S4_SPLIT_MIN_VISITS", 2), 1, 65535);
        stat = option("S4_SPLIT_VERBOSE", 0);
        shadow = option("S4_SPLIT_SHADOW", 0);
        if (!capacity || !cap) {
            active = false;
            return;
        }
        size_t avail, total;
        CK(musaMemGetInfo(&avail, &total));
        const size_t reserve = 3ULL * 1024 * 1024 * 1024;
        if (avail <= reserve + size_t(capacity) * 3 * bytes) {
            fprintf(stderr, "S4 split disabled: insufficient memory for %d complete experts\n", capacity);
            active = false;
            return;
        }
        if (const char *name = getenv("S4_SPLIT_PLAN")) {
            planned = true;
            std::ifstream f(name);
            if (!f) {
                fprintf(stderr, "Cannot open expert plan\n");
                std::abort();
            }
            int l, e;
            while (live < capacity && f >> l >> e) {
                if (l < 0 || l >= L || e < 0 || e >= E || slots[l][e].slot >= 0)
                    std::abort();
                slots[l][e].slot = live++;
            }
            if (!live)
                std::abort();
        }
        CK(musaStreamCreateWithFlags(&st, musaStreamNonBlocking));
        CK(musaMalloc((void **)&weights, size_t(capacity) * 3 * bytes));
        grouped = option("S4_GROUP", 1) != 0;
        seed = std::clamp(option("S4_SEED_PER_LAYER", 0), 0, npages);
        seed_min = std::clamp(option("S4_SEED_MIN_POS", 128), 7, 512);
        for (int i = 0; i < ring; i++) {
            CK(musaHostAlloc((void **)&staging[i], size_t(npages) * bytes, musaHostAllocDefault));
            CK(musaEventCreateWithFlags(&signal[i], musaEventDisableTiming));
        }
        CK(musaMalloc((void **)&dx, max_batch * 20 * sizeof(A)));
        CK(musaHostAlloc((void **)&xin, max_batch * 20 * sizeof(A), musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&mx, xin, 0));
        CK(musaHostAlloc((void **)&out, max_batch * 5120 * sizeof(float), musaHostAllocMapped));
        CK(musaHostGetDevicePointer((void **)&dout, out, 0));
        fprintf(stderr, "S4 split initialized capacity=%d cap=%d planned=%d shadow=%d min_visits=%d\n",
                capacity, cap, planned, shadow, min_visits);
    }
    void reset() {
        if (st) {
            musaStreamSynchronize(st);
            for (int i = 0; i < ring; i++) {
                musaFreeHost(staging[i]);
                musaEventDestroy(signal[i]);
            }
            musaStreamDestroy(st);
            musaFree(weights);
            musaFree(dx);
            musaFreeHost(xin);
            musaFreeHost(out);
            st = nullptr;
        }
        // Slot keys refer to this model's memory maps. Never reuse them after
        // the model has gone away. Launch a new process for a different model.
        active = false;
    }
    ~Resources() {
        if (st)
            reset();
    }
};
Resources cache;
} // namespace
extern "C" uint64_t s4_submit(const char *name, const void *w, const void *acts, const int *ids, int d,
                              int nr, int nx, int t, int *submitted, struct s4_pages **copy,
                              unsigned char *chosen) {
    *copy = nullptr;
    *submitted = 0;
    if (t < 1 || t > 512 || !(nx == 1 || nx == 6))
        return 0;
    int layer = -1;
    if (sscanf(name, "blk.%d.", &layer) != 1 || layer < 0 || layer >= L)
        return 0;
    int proj = strstr(name, ".ffn_gate_exps.weight")   ? 0
               : strstr(name, ".ffn_up_exps.weight")   ? 1
               : strstr(name, ".ffn_down_exps.weight") ? 2
                                                       : -1;
    if (proj < 0 || (proj == 2 ? (d != 2304 || nr != 5120) : (d != 5120 || nr != 2304)))
        return 0;
    std::unique_lock<std::mutex> lock(cache.mutex);
    cache.init();
    if (!cache.active)
        return 0;
    auto &key = cache.keys[layer][proj];
    if (key && key != w)
        return 0;
    key = w;
    const int cols = 6 * t;
    const int limit = (cols * cache.cap + 50) / 100;

    cache.width = nr;
    cache.n = 0;
    int freq[E] = {}, first[E], distinct[E], n_distinct = 0;
    for (int j = 0; j < cols; j++) {
        int e = ids[j];
        if (e < 0 || e >= E)
            continue;
        ++cache.seen;
        if (!freq[e]++) {
            distinct[n_distinct++] = e;
            first[e] = j;
        }
    }
    if (!cache.planned && proj == 0 && cache.live < cache.capacity) {
        if (t >= cache.seed_min && cache.seed && !cache.initialized_layer[layer]) {
            cache.initialized_layer[layer] = true;
            std::sort(distinct, distinct + n_distinct,
                      [&](int a, int b) { return freq[a] != freq[b] ? freq[a] > freq[b] : a < b; });
            for (int i = 0; i < std::min(cache.seed, n_distinct) && cache.live < cache.capacity; i++) {
                auto &r = cache.slots[layer][distinct[i]];
                if (r.slot < 0 && freq[distinct[i]] >= 2)
                    r.slot = cache.live++;
            }
        } else if (t <= 6) {
            for (int i = 0; i < n_distinct && cache.live < cache.capacity; i++) {
                auto &r = cache.slots[layer][distinct[i]];
                if (r.slot < 0 && ++r.visits >= cache.min_visits)
                    r.slot = cache.live++;
            }
        }
    }
    // The CPU computes every cold group. Stage the original weights after its
    // workers have touched those pages. A later call may use the device copy.
    int slot_for[E];
    bool selected[E] = {};
    int ready = 0;
    for (int i = 0; i < n_distinct; i++) {
        const int e = distinct[i];
        auto &r = cache.slots[layer][e];
        slot_for[e] = -1;
        if (r.slot < 0)
            continue;
        int slot = r.slot * 3 + proj;
        if (!(r.resident & (1 << proj))) {
            if (cache.pages.count < Resources::npages) {
                cache.prepare_page((const unsigned char *)w + size_t(e) * bytes, slot);
                r.resident |= 1 << proj;
            }
            continue;
        }
        cache.eligible += freq[e];
        slot_for[e] = slot;
        ready += freq[e];
    }
    if (cache.grouped || t > 6) {
        // Offload whole experts so the host does not read a matrix that
        // already served another position on the GPU in this forward.
        if (ready > limit)
            std::sort(distinct, distinct + n_distinct, [&](int a, int b) {
                return freq[a] != freq[b] ? freq[a] < freq[b] : first[a] < first[b];
            });
        int taken = 0;
        for (int i = 0; i < n_distinct && taken < limit; i++) {
            const int e = distinct[i];
            if (slot_for[e] >= 0 && taken + freq[e] <= limit) {
                selected[e] = true;
                taken += freq[e];
            }
        }
    }
    for (int j = 0; j < cols && cache.n < limit; j++) {
        const int e = ids[j];
        if (e < 0 || e >= E || slot_for[e] < 0 || ((cache.grouped || t > 6) && !selected[e]))
            continue;
        chosen[j] = !cache.shadow;
        cache.order[cache.n] = j;
        cache.routes[cache.n++] = {slot_for[e], (j / 6) * nx + (j % 6) % nx};
    }
    if (cache.pages.count)
        *copy = &cache.pages;
    if (!cache.n) {
        if (cache.pages.count) {
            *submitted = 1;
            lock.release();
        }
        return 0;
    }
    cache.used += cache.n;
    ++cache.launches;
    const int nbytes = t * nx * (d / 256) * sizeof(A);
    memcpy(cache.xin, acts, nbytes);
    stage_raw<1><<<(nbytes / 4 + 127) / 128, 128, 0, cache.st>>>((const uint32_t *)cache.mx,
                                                                 (uint32_t *)cache.dx, nbytes / 4);
    for (int first = 0; first < cache.n; first += 36) {
        Batch b = {};
        int count = std::min(36, cache.n - first);
        std::copy_n(cache.routes + first, count, b.r);
        if (d == 5120) {
            exact2<20><<<dim3((nr + 15) / 16, count), 128, 0, cache.st>>>(cache.weights, cache.dx,
                                                                          cache.dout + first * nr, b);
        } else {
            exact2<9><<<dim3((nr + 15) / 16, count), 128, 0, cache.st>>>(cache.weights, cache.dx,
                                                                         cache.dout + first * nr, b);
        }
    }
    CK(musaGetLastError());
    *submitted = cache.shadow ? 2 : 1;
    lock.release();
    return cache.shadow ? 0 : 1;
}
extern "C" void s4_complete(void *y, size_t nb1, size_t nb2) {
    std::unique_lock<std::mutex> lock(cache.mutex, std::adopt_lock);
    if (cache.n)
        CK(musaStreamSynchronize(cache.st));
    cache.retire_pages();
    for (int j = 0; j < cache.n; j++) {
        int id = cache.order[j];
        float *host = (float *)((char *)y + (id / 6) * nb2 + (id % 6) * nb1);
        const float *gpu = cache.out + cache.width * j;
        if (!cache.shadow) {
            memcpy(host, gpu, cache.width * sizeof(float));
        } else {
            double err = 0, den = 0;
            for (int k = 0; k < cache.width; k++) {
                double dx = double(host[k]) - double(gpu[k]);
                err += dx * dx;
                den += double(host[k]) * host[k];
            }
            double rel = sqrt(err / (den + 1e-30));
            if (!std::isfinite(rel) || rel > 0.0002 || (rel != 0 && !getenv("S4_CHECK_TILED"))) {
                fprintf(stderr, "split validation failed: rel=%g idx=%d\n", rel, id);
                std::abort();
            }
            cache.peak = std::max(cache.peak, rel);
            cache.checked++;
        }
    }
    if (cache.n && cache.stat && (cache.launches < 4 || cache.launches % 120 == 0)) {
        fprintf(stderr,
                "S4 split %lu calls, %d slots, %lu loaded, routed %lu / %lu / %lu, checked=%lu max_rel=%g\n",
                cache.launches, cache.live, cache.uploads, cache.used, cache.eligible, cache.seen,
                cache.checked, cache.peak);
    }
}
extern "C" void s4_dense_rows(const void *, const void *, void *, int, int, int, int, int, size_t, size_t,
                              int);
extern "C" __attribute__((visibility("default"))) const s4_ops *s4_get_ops() {
    static const s4_ops api = {S4_HYBRID_ABI, s4_dense_rows, s4_submit, s4_complete};
    return &api;
}

extern "C" void s4_release_rows();
extern "C" __attribute__((visibility("default"))) void s4_release_model() {
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.reset();
    s4_release_rows();
    fprintf(stderr, "S4 hybrid resources released before backend shutdown\n");
}
