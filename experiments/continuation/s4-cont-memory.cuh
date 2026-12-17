// The host matches every row against its retained, exact FP16 image.
// Only verified, unchanged rows may keep a device copy across requests.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
namespace s4_cont_gpu {
struct History {
    half *keys = nullptr;
    uint16_t *image = nullptr;
    int capacity = 0, known = 0;
    void clear() {
        if (keys)
            musaFree(keys);
        if (image)
            musaFreeHost(image);
        keys = nullptr;
        image = nullptr;
        capacity = known = 0;
    }
    bool reserve(int count) {
        if (capacity >= count)
            return true;
        clear();
        const int grow = ((count + 4095) / 4096) * 4096;
        if (musaMalloc((void **)&keys, size_t(grow) * 256) != musaSuccess ||
            musaHostAlloc((void **)&image, size_t(grow) * 256, musaHostAllocDefault) != musaSuccess) {
            clear();
            return false;
        }
        capacity = grow;
        return true;
    }
};
struct Buffers {
    float *host = nullptr, *answer = nullptr, *device = nullptr, *scores = nullptr;
    musaStream_t stream = nullptr;
    int maxq = 0;
    size_t maxout = 0;
    History layer[4];
    unsigned long long calls = 0, updated = 0, rows = 0;
    void clear() {
        if (stream)
            musaStreamSynchronize(stream);
        if (host)
            musaFreeHost(host);
        if (answer)
            musaFreeHost(answer);
        if (device)
            musaFree(device);
        if (scores)
            musaFree(scores);
        host = answer = device = scores = nullptr;
        maxq = 0;
        maxout = 0;
        for (auto &a : layer)
            a.clear();
        if (stream)
            musaStreamDestroy(stream);
        stream = nullptr;
    }
    bool allocate(int nt, int nk) {
        if (!stream && musaStreamCreateWithFlags(&stream, musaStreamNonBlocking) != musaSuccess)
            return false;
        if (nt > maxq) {
            if (host)
                musaFreeHost(host);
            if (device)
                musaFree(device);
            host = device = nullptr;
            maxq = std::max(64, nt);
            size_t n = size_t(maxq) * 4128 * 4;
            if (musaHostAlloc((void **)&host, n, musaHostAllocDefault) != musaSuccess ||
                musaMalloc((void **)&device, n) != musaSuccess) {
                clear();
                return false;
            }
        }
        if (size_t(nk) * nt > maxout) {
            if (answer)
                musaFreeHost(answer);
            if (scores)
                musaFree(scores);
            scores = answer = nullptr;
            maxout = size_t(nk) * nt;
            if (musaMalloc((void **)&scores, maxout * 4) != musaSuccess ||
                musaHostAlloc((void **)&answer, maxout * 4, musaHostAllocDefault) != musaSuccess) {
                clear();
                return false;
            }
        }
        return true;
    }
};
static Buffers mem;
static std::mutex guard;
} // namespace s4_cont_gpu
extern "C" uint16_t *s4_cont_image(int layer, int nt, int nk, int *known) {
    using namespace s4_cont_gpu;
    if (layer < 0 || layer >= 4 || nt < 1 || nt > 128 || nk < 1 || nk > 262144)
        return nullptr;
    guard.lock();
    if (musaSetDevice(0) != musaSuccess || !mem.allocate(nt, nk) || !mem.layer[layer].reserve(nk)) {
        guard.unlock();
        return nullptr;
    }
    auto &kv = mem.layer[layer];
    *known = kv.known;
    return kv.image;
}
extern "C" const float *s4_cont_score(int layer, const float *q, const float *w, int nt, int nk, int first,
                                      int end) {
    using namespace s4_cont_gpu;
    std::unique_lock<std::mutex> lock(guard, std::adopt_lock);
    auto &kv = mem.layer[layer];
    auto st = mem.stream;
    if (first < 0 || end > nk) {
        kv.known = 0;
        return nullptr;
    }
    const size_t count = size_t(nt) * 4096;
    std::memcpy(mem.host, q, count * 4);
    std::memcpy(mem.host + count, w, nt * 32 * 4);
    kv.known = 0;
#define S4_CONT_TRY(x)                                                                                       \
    do {                                                                                                     \
        if ((x) != musaSuccess) {                                                                            \
            musaStreamSynchronize(st);                                                                       \
            return nullptr;                                                                                  \
        }                                                                                                    \
    } while (0)
    if (end > first) {
        S4_CONT_TRY(musaMemcpyAsync(kv.keys + size_t(first) * 128, kv.image + size_t(first) * 128,
                                    size_t(end - first) * 256, musaMemcpyHostToDevice, st));
        mem.updated += end - first;
    }
    S4_CONT_TRY(musaMemcpyAsync(mem.device, mem.host, size_t(nt) * 4128 * 4, musaMemcpyHostToDevice, st));
    index16<1, 8, 128><<<dim3((nk + 63) / 64, nt), 128, 0, st>>>(mem.device, kv.keys, mem.device + count,
                                                                 mem.scores, nt, nk);
    S4_CONT_TRY(musaGetLastError());
    S4_CONT_TRY(musaMemcpyAsync(mem.answer, mem.scores, size_t(nk) * nt * 4, musaMemcpyDeviceToHost, st));
    S4_CONT_TRY(musaStreamSynchronize(st));
#undef S4_CONT_TRY
    kv.known = nk;
    mem.calls++;
    mem.rows += nk;
    if (std::getenv("S4_CONTINUATION_TRACE") && (mem.calls <= 6 || mem.calls % 128 == 0))
        std::fprintf(
            stderr,
            "S4 continuation mirror layer=%d t=%d nk=%d copy=%d calls=%llu rows=%llu refreshed=%llu\n", layer,
            nt, nk, std::max(end - first, 0), mem.calls, mem.rows, mem.updated);
    lock.release();
    return mem.answer;
}
extern "C" void s4_cont_finish() { s4_cont_gpu::guard.unlock(); }
extern "C" void s4_cont_release() {
    using namespace s4_cont_gpu;
    std::lock_guard<std::mutex> lock(guard);
    if (mem.calls)
        std::fprintf(stderr, "S4 continuation final mirror calls=%llu rows=%llu refreshed=%llu\n", mem.calls,
                     mem.rows, mem.updated);
    mem.clear();
}
