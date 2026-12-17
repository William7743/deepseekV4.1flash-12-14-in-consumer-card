// Requires a successful s4_cont_image on the same thread. Its lock protects
// the old device image, the query, and the result until s4_cont_finish.
// Validation reads the host image while the GPU reads its separate copy.
extern "C" int s4_cont_prime(int layer, const float *q, const float *w, int nt, int nk, int first, int last) {
    using namespace s4_cont_gpu;
    auto &kv = mem.layer[layer];
    if (nt > 6 || nk < 16384 || nk % 64 || kv.known < nk)
        return 0;
    const size_t count = size_t(nt) * 4096;
    std::memcpy(mem.host, q, count * sizeof(float));
    std::memcpy(mem.host + count, w, nt * 32 * sizeof(float));
    const auto st = mem.stream;
    auto failed = [&]() {
        musaStreamSynchronize(st);
        kv.known = 0;
        guard.unlock();
        return -1;
    };
    if (last > first) {
        if (first < 0 || last > nk) return failed();
        if (musaMemcpyAsync(kv.keys + size_t(first) * 128, kv.image + size_t(first) * 128,
                            size_t(last - first) * 256, musaMemcpyHostToDevice, st) != musaSuccess)
            return failed();
        mem.updated += last - first;
    }
    if (musaMemcpyAsync(mem.device, mem.host, size_t(nt) * 4128 * sizeof(float),
                        musaMemcpyHostToDevice, st) != musaSuccess)
        return failed();
    index16<1, 8, 128><<<dim3(nk / 64, nt), 128, 0, st>>>(
        mem.device, kv.keys, mem.device + count, mem.scores, nt, nk);
    if (musaGetLastError() != musaSuccess)
        return failed();
    return 1;
}

// Pairs come from disjoint, ordered CPU work partitions. Include every
// changed row. Coalescing nearby changes may copy some clean rows too.
extern "C" const float *s4_cont_repair(int layer, int nt, int nk, const int *ranges, int nr) {
    using namespace s4_cont_gpu;
    std::unique_lock<std::mutex> lock(guard, std::adopt_lock);
    auto &kv = mem.layer[layer];
    auto st = mem.stream;
    kv.known = 0;
    auto failed = [&]() -> const float * {
        musaStreamSynchronize(st);
        return nullptr;
    };
    if (nk <= 0 || nk % 64 || nt < 1 || nt > 6 || nr < 0 || nr > 64 || !ranges)
        return failed();
    int partition[128], spans = 0;
    for (int j = 0; j < nr; ++j) {
        const int lo = ranges[2 * j], hi = ranges[2 * j + 1];
        if (lo < 0 || hi <= lo || hi > nk || (spans && lo < partition[2 * spans - 1]))
            return failed();
        if (spans && lo - partition[2 * spans - 1] <= 256) {
            partition[2 * spans - 1] = hi;
        } else {
            partition[2 * spans] = lo;
            partition[2 * spans + 1] = hi;
            ++spans;
        }
    }
    // Bound submission overhead when many unrelated segments have changed.
    if (spans > 4) {
        partition[1] = partition[2 * spans - 1];
        spans = 1;
    }
    const size_t count = size_t(nt) * 4096;
    for (int j = 0; j < spans; ++j) {
        const int lo = partition[2 * j], hi = partition[2 * j + 1];
        if (musaMemcpyAsync(kv.keys + size_t(lo) * 128, kv.image + size_t(lo) * 128,
                            size_t(hi - lo) * 256, musaMemcpyHostToDevice, st) != musaSuccess)
            return failed();
        const int begin = lo / 64 * 64, end = (hi + 63) / 64 * 64;
        // No partial workgroups: nk is the true output stride and we never
        // launch a thread past the end of the allocated key image.
        index16<1, 8, 128><<<dim3((end - begin) / 64, nt), 128, 0, st>>>(
            mem.device, kv.keys + size_t(begin) * 128, mem.device + count,
            mem.scores + begin, nt, nk);
        if (musaGetLastError() != musaSuccess)
            return failed();
        mem.updated += hi - lo;
    }
    if (musaMemcpyAsync(mem.answer, mem.scores, size_t(nk) * nt * sizeof(float),
                       musaMemcpyDeviceToHost, st) != musaSuccess)
        return failed();
    if (musaStreamSynchronize(st) != musaSuccess)
        return nullptr;
    kv.known = nk;
    mem.calls++;
    mem.rows += nk;
    if (std::getenv("S4_CONTINUATION_TRACE") && (mem.calls < 10 || mem.calls % 128 == 0))
        std::fprintf(stderr, "S4 history layer=%d t=%d nk=%d spans=%d calls=%llu changed-range-rows=%llu\n",
                     layer, nt, nk, spans, mem.calls, mem.updated);
    lock.release();
    return mem.answer;
}
