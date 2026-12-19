// Compile inside the existing MUSA bridge after the anonymous namespace.
// Read only host metadata. A missing, unallocated slot in a full bank cannot
// be promoted in the ensuing short gate call. A failed query is a no-op.
extern "C" __attribute__((visibility("default"))) int
s68_cpu_only(int layer, const void * gate, const int * expert, int count, int * out) {
    if (layer < 0 || layer >= L || !gate || !expert || !out || count < 1 || count > 36) return 0;
    std::unique_lock<std::mutex> lock(cache.mutex, std::try_to_lock);
    if (!lock.owns_lock() || !cache.active || cache.shadow || !s4_progress_graph() ||
        cache.live != cache.capacity || cache.keys[layer][0] != gate) return 0;
    int n = 0;
    for (int j = 0; j < count; ++j) {
        const int e = expert[j];
        if (e < 0 || e >= E) return 0;
        if (cache.slots[layer][e].slot < 0) out[n++] = e;
    }
    return n;
}
