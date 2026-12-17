// Compiled into the one-slot, one-model projection library.
#include "balance.cuh"
struct WorkingSet {
    static constexpr int N = L * E;
    struct Sample {
        s19balance::Trace trace{};
        unsigned char seen[N] = {};
        unsigned int distinct[N] = {};
        unsigned int positions[N] = {};
        unsigned int crowded[N] = {};
        unsigned long hits = 0, visits = 0, group = 0;
        int groups = 0;
        void add(int layer, int nt, const int *freq, const int *list, int n) {
            for (int k = 0; k < n; ++k)
                seen[layer * E + list[k]] = 1;
            trace.add(layer, nt, freq, list, n);
            if (nt > 6) {
                for (int i = 0; i < n; i++)
                    if (freq[list[i]] >= 8)
                        ++crowded[layer * E + list[i]];
                return;
            }
            if (!layer)
                groups++;
            for (int i = 0; i < n; ++i) {
                const int e = list[i], j = layer * E + e;
                distinct[j]++;
                positions[j] += freq[e];
                visits++;
                group += freq[e];
                if (cache.slots[layer][e].resident == 7)
                    hits++;
            }
        }
    };
    int last_epoch = -1, family = -1;
    Sample now, learned[2];
    int revisions = 0;
    bool ready[2] = {};
    double last_score[N] = {};
    bool enabled = false;
    int percent = 55, crowd = 25, prefer = 0, transfer = 1, refresh = 0;
    // All worker calls refer to disjoint output partitions. If the host
    // cannot launch another thread, process the remaining partitions here.
    template <class Pass> static void run_workers(int workers, Pass pass) {
        std::vector<std::thread> team;
        team.reserve(workers - 1);
        int from = 1;
        try {
            for (; from < workers; from++)
                team.emplace_back(pass, from);
        } catch (const std::system_error &) {
            for (int i = from; i < workers; i++)
                pass(i);
        }
        pass(0);
        for (auto &w : team)
            w.join();
    }
    static double clockms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    static void copy_page(const unsigned char *w, int slot) {
        cache.prepare_page(w, slot);
        memcpy(cache.pages.stage + size_t(cache.pages.count - 1) * bytes, w, bytes);
    }
    static void install(const std::vector<int> &ids) {
        const int previous = cache.width;
        for (int p = 0; p < 3; p++) {
            cache.width = (p == 2 ? 5120 : 2304);
            for (int i : ids) {
                Record &dst = cache.slots[i / E][i % E];
                if ((dst.resident >> p) & 1)
                    continue;
                const unsigned char *src = (const unsigned char *)cache.keys[i / E][p] + size_t(i % E) * bytes;
                copy_page(src, dst.slot * 3 + p);
                dst.resident |= 1 << p;
                if (cache.pages.count == Resources::npages)
                    cache.retire_pages();
            }
            cache.retire_pages();
        }
        CK(musaStreamSynchronize(cache.st));
        cache.width = previous;
    }
    // One synchronous population pass at a plan change. WAIT for host
    // mappings to become readable here instead of faulting them on decode.
    // Operate only on known CPU projections in the immutable file maps.
    void populate(const std::vector<uint8_t> &keep) {
#if defined(MADV_POPULATE_READ)
        const int workers = std::clamp(option("S19_MAP_THREADS", 0), 0, 8);
        if (!workers || sysconf(_SC_PAGESIZE) != 4096)
            return;
        struct Extent {
            uintptr_t a, end;
        };
        std::vector<Extent> files;
        for (int j = 0; j < N; j++) {
            if (!learned[0].seen[j] && !learned[1].seen[j])
                continue;
            if (keep[j] && !learned[0].crowded[j] && !learned[1].crowded[j])
                continue;
            for (int k = 0; k < 3; k++) {
                const uintptr_t p = uintptr_t(cache.keys[j / E][k]) + size_t(j % E) * bytes;
                files.push_back({p & ~uintptr_t(4095), (p + bytes + 4095) & ~uintptr_t(4095)});
            }
        }
        const double start = clockms();
        std::sort(files.begin(), files.end(), [](const Extent &a, const Extent &b) { return a.a < b.a; });
        std::vector<Extent> ranges;
        for (auto f : files) {
            if (!ranges.empty() && ranges.back().end >= f.a &&
                ranges.back().end - ranges.back().a < (size_t(32) << 20))
                ranges.back().end = std::max(ranges.back().end, f.end);
            else
                ranges.push_back(f);
        }
        int failed[8] = {};
        auto pass = [&](int rank) {
            for (size_t i = ranges.size() * rank / workers; i < ranges.size() * (rank + 1) / workers; i++) {
                auto f = ranges[i];
                if (madvise((void *)f.a, f.end - f.a, MADV_POPULATE_READ))
                    failed[rank]++;
            }
        };
        run_workers(workers, pass);
        int errors = 0;
        for (int n : failed)
            errors += n;
        fprintf(stderr, "S19 populate workers=%d spans=%zu errors=%d ms=%.3f\n", workers, ranges.size(), errors,
                clockms() - start);
#else
        (void)keep;
#endif
    }
    // The allocator may leave hot CPU copies belonging only to a retired
    // workload. Remove only whole interior pages actually encountered here.
    // Intersecting or shared border pages are left in place.
    unsigned char ever[N] = {};
    long long release_interior(const int j) {
        long long advised = 0;
        for (int p = 0; p < 3; p++) {
            const uintptr_t x = uintptr_t(cache.keys[j / E][p]) + size_t(j % E) * bytes;
            const uintptr_t a = (x + 4095) & ~uintptr_t(4095);
            const uintptr_t b = (x + bytes) & ~uintptr_t(4095);
            if (a < b && madvise((void *)a, b - a, MADV_PAGEOUT) == 0)
                advised += (b - a);
        }
        return advised;
    }
    void retire_prior() {
        if (!option("S19_RETIRE", 0) || sysconf(_SC_PAGESIZE) != 4096)
            return;
        const double start = clockms();
        int stale = 0, retained = 0;
        long long hints = 0;
        for (int j = 0; j < N; j++) {
            if (learned[0].seen[j] || learned[1].seen[j]) {
                ever[j] = 1;
                retained++;
            } else if (ever[j]) {
                ++stale;
                hints += release_interior(j);
                ever[j] = 0;
            }
        }
        fprintf(stderr, "S19 retired old=%d union=%d advised=%lld ms=%.3f\n", stale, retained, hints,
                clockms() - start);
    }
    void audit_pages(const std::vector<uint8_t> &keep) {
        if (!option("S19_RETIRE", 0) || sysconf(_SC_PAGESIZE) != 4096)
            return;
        const double start = clockms();
        int host = 0, have = 0, empty = 0, lost[2] = {}, count[2] = {};
        unsigned char present[1024];
        for (int j = 0; j < N; j++) {
            if (!(learned[0].seen[j] || learned[1].seen[j]))
                continue;
            if (keep[j] && !learned[0].crowded[j] && !learned[1].crowded[j])
                continue;
            ++host;
            for (int k = 0; k < 3; k++) {
                const uintptr_t x = uintptr_t(cache.keys[j / E][k]) + size_t(j % E) * bytes;
                const uintptr_t a = x & ~uintptr_t(4095);
                const size_t n = (x - a + bytes + 4095) / 4096;
                if (n > sizeof(present) || mincore((void *)a, n * 4096, present))
                    continue;
                int missing = 0;
                for (size_t i = 0; i < n; i++)
                    missing += !(present[i] & 1);
                for (int s = 0; s < 2; s++)
                    if (learned[s].seen[j] && (!keep[j] || learned[s].crowded[j])) {
                        count[s] += int(n);
                        lost[s] += missing;
                    }
                have += int(n) - missing;
                empty += missing;
            }
        }
        fprintf(stderr, "S19 footprint host=%d ready=%d missing=%d long=%d miss0=%d code=%d miss1=%d ms=%.3f\n",
                host, have, empty, count[0], lost[0], count[1], lost[1], clockms() - start);
    }
    // Submit reads for the *new* device owners before copying their pages
    // from the random-access mapping. Reuse the same bounded scan for the
    // complementary host set once the device-only pages can be reclaimed.
    void stage_host(const std::vector<uint8_t> &keep, bool install_phase = false) {
        const int workers = std::clamp(option("S19_PRIME_WORKERS", 1), 1, 8);
        if (sysconf(_SC_PAGESIZE) != 4096)
            return;
        const double start = clockms();
        struct Counters {
            int missing = 0, submitted = 0, failed = 0;
        };
        alignas(64) Counters totals[8];
        auto pass = [&](int rank) {
            Counters c;
            unsigned char present[1024];
            for (int j = N * rank / workers; j < N * (rank + 1) / workers; j++) {
                if (!learned[0].seen[j] && !learned[1].seen[j])
                    continue;
                const auto &current = cache.slots[j / E][j % E];
                if (install_phase) {
                    if (!keep[j] || current.resident == 7)
                        continue;
                } else if (keep[j] && !learned[0].crowded[j] && !learned[1].crowded[j])
                    continue;
                for (int p = 0; p < 3; p++) {
                    if (install_phase && (current.resident & (1 << p)))
                        continue;
                    const uintptr_t addr = (uintptr_t)cache.keys[j / E][p] + size_t(j % E) * bytes;
                    const uintptr_t lo = addr & ~uintptr_t(4095);
                    const size_t n = ((addr - lo) + bytes + 4095) / 4096;
                    if (n > sizeof(present) || mincore((void *)lo, n * 4096, present) != 0) {
                        c.failed++;
                        continue;
                    }
                    for (size_t i = 0; i < n;) {
                        if (present[i] & 1) {
                            i++;
                            continue;
                        }
                        size_t end = i;
                        while (end < n && end - i < 512 && !(present[end] & 1))
                            end++;
                        c.missing += int(end - i);
                        if (madvise((void *)(lo + i * 4096), (end - i) * 4096, MADV_WILLNEED))
                            c.failed++;
                        else
                            c.submitted++;
                        i = end;
                    }
                }
            }
            totals[rank] = c;
        };
        run_workers(workers, pass);
        Counters c;
        for (auto &item : totals) {
            c.missing += item.missing;
            c.submitted += item.submitted;
            c.failed += item.failed;
        }
        fprintf(stderr, "S19 %s pages missing=%d issued=%d failed=%d workers=%d ms=%.3f\n",
                install_phase ? "incoming" : "host", c.missing, c.submitted, c.failed, workers,
                clockms() - start);
    }
    int allocate() {
        if (!cache.active || !cache.st || !cache.prefill_safe || cache.shadow || cache.planned || !ready[0] ||
            !ready[1] || cache.pages.count)
            return 0;
        for (int l = 0; l < L; l++)
            for (int p = 0; p < 3; p++)
                if (!cache.keys[l][p])
                    return 0;
        const double start = clockms();
        CK(musaStreamSynchronize(cache.st));
        std::vector<int> rank, freed, load;
        for (int j = 0; j < N; ++j) {
            bool tile = false;
            double total = 0.0;
            for (int a = 0; a < 2; a++) {
                const Sample &s = learned[a];
                tile |= s.crowded[j] > 0;
                const double w = a == 0 ? 100 - percent : percent;
                total += w * ((100 - prefer) * s.distinct[j] / double(s.visits) +
                              prefer * s.positions[j] / double(s.group));
            }
            if (tile)
                total *= crowd * .01;
            last_score[j] = total;
            if (total > 0)
                rank.push_back(j);
        }
        if (rank.size() < size_t(cache.capacity))
            return 0;
        std::sort(rank.begin(), rank.end(), [this](int a, int b) {
            if (last_score[a] != last_score[b])
                return last_score[a] > last_score[b];
            return a < b;
        });
        if (option("S19_BALANCED", 0)) {
            std::vector<int> cpu(N), seen(N);
            for (int j = 0; j < N; j++) {
                cpu[j] = learned[0].crowded[j] || learned[1].crowded[j];
                seen[j] = learned[0].seen[j] || learned[1].seen[j];
            }
            auto chosen = s19balance::choose(learned[0].trace, learned[1].trace, cpu.data(), seen.data(),
                                             last_score, cache.capacity, percent, option("S19_DUP", 64),
                                             option("S19_COST0", 42) * .01, option("S19_COST1", 35) * .01,
                                             option("S19_DUP_COST", 30) * .01);
            if (chosen.size() == size_t(cache.capacity))
                rank.swap(chosen);
            else
                return 0;
        }
        rank.resize(cache.capacity);
        std::vector<uint8_t> keep(N), owners(cache.capacity);
        for (int j : rank)
            keep[j] = 1;
        const int max_mib = std::clamp(option("S19_HOST_MIB", 81920), 1, 102400);
        int cost = 0;
        for (int j = 0; j < N; j++) {
            if (!learned[0].seen[j] && !learned[1].seen[j])
                continue;
            cost += !keep[j] || learned[0].crowded[j] || learned[1].crowded[j];
        }
        if (!s19balance::fits(cost, bytes, max_mib)) {
            fprintf(stderr, "S19 declined host=%d budgetMiB=%d\n", cost, max_mib);
            return 0;
        }
        for (int j = 0; j < N; j++) {
            Record &r = cache.slots[j / E][j % E];
            if (r.slot < 0)
                continue;
            if (r.slot >= cache.capacity || owners[r.slot]++)
                std::abort();
            if (!keep[j]) {
                freed.push_back(r.slot);
                r = Record{};
            }
        }
        for (int j = cache.live; j < cache.capacity; j++)
            freed.push_back(j);
        const int changed = (int)freed.size();
        unsigned long long assigned[2] = {};
        int cpu_groups = 0;
        for (int j : rank) {
            Record &r = cache.slots[j / E][j % E];
            if (r.slot < 0) {
                if (freed.empty())
                    std::abort();
                r.slot = freed.back();
                freed.pop_back();
                r.resident = 0;
            }
            if (r.resident != 7)
                load.push_back(j);
            for (int k = 0; k < 2; k++)
                assigned[k] += learned[k].positions[j];
            cpu_groups += learned[0].crowded[j] || learned[1].crowded[j];
        }
        if (!freed.empty())
            std::abort();
        cache.live = cache.capacity;
        std::fill(owners.begin(), owners.end(), 0);
        for (int j : rank) {
            const Record &r = cache.slots[j / E][j % E];
            if (r.slot < 0 || r.slot >= cache.capacity || owners[r.slot]++)
                std::abort();
        }
        const double mapped = clockms();
        if (transfer)
            retire_prior();
        if (transfer && option("S19_INCOMING", 0))
            stage_host(keep, true);
        const double ready_time = clockms();
        if (transfer)
            install(load);
        const double upload_time = clockms();
        if (transfer && option("S19_COOL", 0)) {
            const int workers = std::clamp(option("S19_COOL_WORKERS", 1), 1, 8);
            const bool pageout = option("S19_PAGEOUT", 0) != 0;
            int hints[8] = {}, errors[8] = {};
            auto pass = [&](int id) {
                int h = 0, f = 0;
                if (sysconf(_SC_PAGESIZE) == 4096)
                    for (size_t i = rank.size() * id / workers; i < rank.size() * (id + 1) / workers; i++) {
                        const int j = rank[i];
                        if (learned[0].crowded[j] || learned[1].crowded[j])
                            continue;
                        for (int p = 0; p < 3; p++) {
                            const uintptr_t addr = uintptr_t(cache.keys[j / E][p]) + size_t(j % E) * bytes;
                            const uintptr_t lo = (addr + 4095) & ~uintptr_t(4095);
                            const uintptr_t hi = (addr + bytes) & ~uintptr_t(4095);
                            if (lo < hi) {
                                ++h;
                                if (madvise((void *)lo, hi - lo, pageout ? MADV_PAGEOUT : MADV_COLD))
                                    ++f;
                            }
                        }
                    }
                hints[id] = h;
                errors[id] = f;
            };
            run_workers(workers, pass);
            for (int i = 1; i < workers; i++) {
                hints[0] += hints[i];
                errors[0] += errors[i];
            }
            fprintf(stderr, "S19 gpu-only pages cold_hint=%d failures=%d workers=%d\n", hints[0], errors[0],
                    workers);
        }
        fprintf(stderr, "S19 phases install_ms=%.3f release_ms=%.3f\n", upload_time - ready_time,
                clockms() - upload_time);
        if (transfer && option("S19_PRIME", 0))
            stage_host(keep);
        if (transfer)
            populate(keep);
        if (transfer)
            audit_pages(keep);
        capture_dense();
        ++revisions;
        fprintf(stderr,
                "S19 rebalance rev=%d capacity=%d changed=%d missing=%zu eager=%d cpu_groups=%d cover0=%.5f "
                "cover1=%.5f map_ms=%.3f total_ms=%.3f\n",
                revisions, cache.capacity, changed, load.size(), transfer, cpu_groups,
                assigned[0] / double(learned[0].group), assigned[1] / double(learned[1].group), mapped - start,
                clockms() - start);
        return changed;
    }
    void boundary() {
        if (std::getenv("S4_MIXED_WORKLOAD"))
            return;
        const char *file = getenv("S19_FAMILY");
        if (!file)
            return;
        int next = -1, epoch = -1;
        FILE *f = fopen(file, "r");
        if (!f)
            std::abort();
        int ok = fscanf(f, "%d %d", &next, &epoch);
        fclose(f);
        if (ok != 2 || next < 0 || next > 1 || epoch < 0)
            std::abort();
        begin(next, epoch, false);
    }
    void fill_gaps(int next) {
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps != 4096 || !revisions || next < 0 || next > 1 || !cache.active || !cache.st)
            return;
        const int ceiling = std::clamp(option("S19_REPAIR_MB", 0), 0, 8192) * 256;
        if (ceiling <= 0)
            return;
        double t = clockms();
        int absent = 0, reads = 0, failed = 0;
        unsigned char present[1024];
        for (int id = 0; id < N && absent < ceiling; id++) {
            if (!learned[next].seen[id])
                continue;
            const auto &r = cache.slots[id / E][id % E];
            if (r.slot >= 0 && r.resident == 7 && !learned[next].crowded[id])
                continue;
            for (int k = 0; k < 3 && absent < ceiling; k++) {
                const auto *row = cache.keys[id / E][k];
                if (!row)
                    continue;
                uintptr_t addr = (uintptr_t)row + size_t(id % E) * bytes;
                const uintptr_t base = addr & ~uintptr_t(4095);
                const size_t count = (addr - base + bytes + 4095) / 4096;
                if (count > sizeof(present) || mincore((void *)base, count * 4096, present) != 0) {
                    failed++;
                    continue;
                }
                for (size_t i = 0; i < count && absent < ceiling;) {
                    if (present[i] & 1) {
                        ++i;
                        continue;
                    }
                    size_t j = i + 1;
                    while (j < count && !(present[j] & 1) && j - i < 512 && int(j - i) < ceiling - absent)
                        ++j;
                    absent += int(j - i);
                    if (madvise((void *)(base + i * 4096), (j - i) * 4096, MADV_WILLNEED) != 0)
                        failed++;
                    else
                        reads++;
                    i = j;
                }
            }
        }
        fprintf(stderr, "S19 repair class=%d pages=%d groups=%d failures=%d ms=%.3f\n", next, absent, reads,
                failed, clockms() - t);
    }
    // Single private server. Restrict host retention to this draft checkpoint.
    // Never pin the mapped target experts or the unbounded n-gram table here.
    static void keep_draft() {
        static bool attempted = false;
        const char *draft = std::getenv("DRAFT");
        if (attempted || !draft || !option("S19_DRAFT_PIN", 0))
            return;
        attempted = true;
        char resolved[4096];
        if (!realpath(draft, resolved))
            return;
        std::ifstream maps("/proc/self/maps");
        std::string line;
        const size_t max_bytes = size_t(8192) << 20;
        size_t bytes = 0;
        int failed = 0;
        while (std::getline(maps, line)) {
            unsigned long start, end;
            int n = 0;
            char perm[5] = {};
            if (sscanf(line.c_str(), "%lx-%lx %4s %*s %*s %*s %n", &start, &end, perm, &n) != 3 || n <= 0 ||
                line.substr(n) != resolved || perm[0] != 'r' || perm[1] != '-' || end <= start ||
                end - start > max_bytes - bytes)
                continue;
            if (mlock2(reinterpret_cast<void *>(start), end - start, MLOCK_ONFAULT))
                failed++;
            else
                bytes += end - start;
        }
        fprintf(stderr, "S19 draft pin mapped=%zu failed=%d\n", bytes, failed);
    }
    // A single new prompt should not evict the two learned populations.
    // Two similar, substantially different observation windows can replace
    // one side. The original membership is always recomputed on both sides.
    std::unique_ptr<Sample> probe[2];
    static double distance(const Sample &x, const Sample &y) {
        if (!x.visits || !y.visits)
            return 1.0;
        double common = 0.0;
        for (int j = 0; j < N; j++)
            common += std::min(x.distinct[j] / double(x.visits), y.distinct[j] / double(y.visits));
        return std::clamp(1.0 - common, 0.0, 1.0);
    }
    bool change() {
        const int threshold = std::clamp(option("S19_DRIFT", 0), 0, 95);
        if (!threshold || now.groups < 12 || !ready[family])
            return false;
        auto &candidate = probe[family];
        const double diff = distance(learned[family], now);
        if (diff < threshold * .01) {
            candidate.reset();
            return false;
        }
        const double again = candidate ? distance(*candidate, now) : 1.;
        const int fast = std::clamp(option("S19_FAST_REFIT", 0), 0, 100);
        const bool stable = (family == 1 && fast > 0 && now.groups >= 24 && diff >= fast * .01) ||
                            again <= std::min(.18, threshold * .005);
        fprintf(stderr, "S19 drift class=%d previous=%.4f second=%.4f replace=%d\n", family, diff, again,
                (int)stable);
        if (stable)
            candidate.reset();
        else
            candidate.reset(new Sample(now));
        return stable;
    }
    // A previously unseen short query needs memory before we know its
    // decode distribution. Look only at the current prefill's router output.
    // Never age a projection used by the long profile or current prefill.
    std::unique_ptr<Sample> pending_code;
    int aged = 0, layers_aged = 0;
    unsigned char processed[L] = {};
    long long hint_bytes = 0;
    double hint_ms = 0;
    // During one unfamiliar short request, protect only mapped host weights
    // that served the long profile. No global VM controls. No weight copies.
    struct Span {
        uintptr_t lo, hi;
    };
    std::vector<Span> protected_ranges;
    bool tried_hold = false;
    double until_ms = 0;
    static bool host_room() {
        std::ifstream lim("/sys/fs/cgroup/memory.max");
        unsigned long long max = 0, anon = 0, value = 0;
        if (!(lim >> max) || max < (96ULL << 30))
            return false;
        std::ifstream stat("/sys/fs/cgroup/memory.stat");
        std::string tag;
        while (stat >> tag >> value)
            if (tag == "anon") {
                anon = value;
                break;
            }
        return anon > 0 && anon <= (12ULL << 30);
    }
    void drop_hold() {
        if (protected_ranges.empty())
            return;
        const double t = clockms();
        int failed = 0;
        for (auto a : protected_ranges)
            if (munlock((void *)a.lo, a.hi - a.lo))
                ++failed;
        fprintf(stderr, "S19 unhold spans=%zu failed=%d ms=%.3f\n", protected_ranges.size(), failed,
                clockms() - t);
        protected_ranges.clear();
    }
    // Trigger once on response finalization. Never run the bank migration
    // on a long request when a new short prompt was seen.
    bool finalized = false;
    int host_missing(int id, std::vector<Span> *parts) {
        int missing = 0;
        unsigned char present[1024];
        for (int k = 0; k < 3; k++) {
            uintptr_t row = (uintptr_t)cache.keys[id / E][k] + size_t(id % E) * bytes;
            uintptr_t lo = row & ~uintptr_t(4095);
            size_t count = (row - lo + bytes + 4095) / 4096;
            if (count > sizeof(present) || mincore((void *)lo, count * 4096, present))
                continue;
            for (size_t i = 0; i < count;) {
                if (present[i] & 1) {
                    i++;
                    continue;
                }
                size_t j = i;
                while (j < count && !(present[j] & 1) && j - i < 512)
                    j++;
                missing += int(j - i);
                if (parts)
                    parts->push_back({lo + i * 4096, lo + j * 4096});
                i = j;
            }
        }
        return missing;
    }
    // Capture presence only. The 1214 Q2_K_S export keeps the dense
    // projections in its last shard, separate from the routed weights.
    std::vector<unsigned char> dense_seen;
    uintptr_t dense_base = 0;
    void capture_dense() {
        if (!option("S19_RESERVE_MIB", 0) || sysconf(_SC_PAGESIZE) != 4096 || dense_base)
            return;
        const char *model = std::getenv("MODEL");
        if (!model)
            return;
        std::string path(model), suffix = "1214-Q2_K_S-00001-of-00006.gguf";
        if (path.size() < suffix.size() || path.substr(path.size() - suffix.size()) != suffix)
            return;
        path.replace(path.size() - suffix.size(), suffix.size(), "1214-Q2_K_S-00006-of-00006.gguf");
        char resolved[4096];
        if (!realpath(path.c_str(), resolved))
            return;
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long a, b;
            int n = 0;
            char perm[5] = {};
            if (sscanf(line.c_str(), "%lx-%lx %4s %*s %*s %*s %n", &a, &b, perm, &n) != 3 || !n ||
                line.substr(n) != resolved || perm[0] != 'r' || perm[1] != '-' || b <= a ||
                b - a < (5ULL << 30) || b - a > (10ULL << 30))
                continue;
            dense_seen.resize((b - a) / 4096);
            if (mincore((void *)a, b - a, dense_seen.data())) {
                dense_seen.clear();
                return;
            }
            dense_base = a;
            size_t count = 0;
            for (auto flag : dense_seen)
                count += (flag & 1);
            fprintf(stderr, "S19 dense resident=%zu pages=%zu\n", count, dense_seen.size());
            return;
        }
    }
    int dense_missing(std::vector<Span> &parts, int room) {
        if (!dense_base || dense_seen.empty() || room <= 0)
            return 0;
        std::vector<unsigned char> v(dense_seen.size());
        if (mincore((void *)dense_base, v.size() * 4096, v.data()))
            return 0;
        int missing = 0;
        for (size_t i = 0; i < v.size() && missing < room;) {
            if (!(dense_seen[i] & 1) || (v[i] & 1)) {
                i++;
                continue;
            }
            size_t j = i;
            while (j < v.size() && (dense_seen[j] & 1) && !(v[j] & 1) && (j - i) < 512 &&
                   int(j - i) < room - missing)
                j++;
            parts.push_back({dense_base + i * 4096, dense_base + j * 4096});
            missing += int(j - i);
            i = j;
        }
        return missing;
    }
    int headroom_pages() {
        const int target = std::clamp(option("S19_RESERVE_MIB", 0), 0, 8192);
        if (!target)
            return 0;
        unsigned long long current = 0, high = 0;
        std::ifstream a("/sys/fs/cgroup/memory.current"), b("/sys/fs/cgroup/memory.high");
        if (!(a >> current) || !(b >> high) || high < (88ULL << 30))
            return 0;
        const auto spare = high > current ? (high - current) >> 12 : 0;
        return std::max(0, target * 256 - int(std::min(spare, 1ULL << 24)));
    }
    void finish_short() {
        if (finalized)
            return;
        finalized = true;
        if (!revisions || family != 1 || !ready[0] || !ready[1] || !now.visits ||
            !option("S19_RESTORE_LONG", 0) || sysconf(_SC_PAGESIZE) != 4096)
            return;
        const double drift = distance(learned[1], now);
        if (drift < .28)
            return;
        const double start = clockms();
        std::vector<Span> missing;
        std::vector<int> usable;
        int absent = 0;
        const int cap = std::clamp(option("S19_FINISH_MIB", 12288), 0, 24576) * 256;
        for (int j = 0; j < N && absent < cap; j++) {
            bool on_gpu = cache.slots[j / E][j % E].resident == 7;
            const auto &l = learned[0];
            if (l.seen[j] && (!on_gpu || l.crowded[j]))
                absent += host_missing(j, &missing);
        }
        const int dense = dense_missing(missing, cap - absent);
        const int reserve = headroom_pages();
        fprintf(stderr, "S19 budget expert_gap=%d dense_gap=%d reserve=%d\n", absent, dense, reserve);
        absent += dense;
        if (!absent && !reserve) {
            fprintf(stderr, "S19 settle pages=0 ms=%.3f\n", clockms() - start);
            return;
        }
        // Reclaim cold, short-only data first. Protect all rows the long
        // profile touched. Prefer prefill-only rows to active decode rows.
        for (int j = 0; j < N; j++) {
            if (learned[0].seen[j] || !now.seen[j])
                continue;
            if (cache.slots[j / E][j % E].resident == 7 && !now.crowded[j])
                continue;
            usable.push_back(j);
        }
        std::sort(usable.begin(), usable.end(), [&](int i, int j) {
            return now.distinct[i] != now.distinct[j] ? now.distinct[i] < now.distinct[j] : i < j;
        });
        const size_t retire = std::min(usable.size(), size_t((absent + reserve + 2831) / 2832 + 24));
        run_workers(4, [&](int k) {
            for (size_t i = retire * k / 4; i < retire * (k + 1) / 4; i++)
                release_interior(usable[i]);
        });
        const int workers = std::clamp(option("S19_PRIME_WORKERS", 1), 1, 8);
        int failures[8] = {};
        run_workers(workers, [&](int k) {
            for (size_t i = missing.size() * k / workers; i < missing.size() * (k + 1) / workers; i++) {
                const auto a = missing[i];
                if (madvise((void *)a.lo, a.hi - a.lo, MADV_WILLNEED))
                    ++failures[k];
            }
        });
#if defined(MADV_POPULATE_READ)
        run_workers(workers, [&](int k) {
            for (size_t i = missing.size() * k / workers; i < missing.size() * (k + 1) / workers; i++) {
                const auto a = missing[i];
                if (madvise((void *)a.lo, a.hi - a.lo, MADV_POPULATE_READ))
                    ++failures[k];
            }
        });
#endif
        int e = 0;
        for (int n : failures)
            e += n;
        fprintf(stderr, "S19 settle pages=%d reclaim=%zu spans=%zu failed=%d ms=%.3f\n", absent, retire,
                missing.size(), e, clockms() - start);
    }
    void hold_long() {
        if (tried_hold)
            return;
        tried_hold = true;
        const int mib = std::clamp(option("S19_ANCHOR_MIB", 0), 0, 60416);
        if (!mib || !host_room())
            return;
        const double t = clockms();
        std::vector<Span> raw, intervals;
        for (int j = 0; j < N; j++) {
            const auto &r = cache.slots[j / E][j % E];
            if (!learned[0].seen[j] || (r.slot >= 0 && r.resident == 7 && !learned[0].crowded[j]))
                continue;
            for (int k = 0; k < 3; k++) {
                const uintptr_t a = uintptr_t(cache.keys[j / E][k]) + size_t(j % E) * bytes;
                raw.push_back({a & ~uintptr_t(4095), (a + bytes + 4095) & ~uintptr_t(4095)});
            }
        }
        std::sort(raw.begin(), raw.end(), [](Span a, Span b) { return a.lo < b.lo; });
        for (auto a : raw) {
            if (!intervals.empty() && intervals.back().hi >= a.lo)
                intervals.back().hi = std::max(a.hi, intervals.back().hi);
            else
                intervals.push_back(a);
        }
        size_t total = 0;
        for (auto a : intervals)
            total += a.hi - a.lo;
        if (total > (size_t(mib) << 20)) {
            fprintf(stderr, "S19 hold skip=%zu capMiB=%d\n", total, mib);
            return;
        }
        protected_ranges.reserve(intervals.size());
        for (auto a : intervals) {
            if (mlock2((void *)a.lo, a.hi - a.lo, MLOCK_ONFAULT) != 0) {
                fprintf(stderr, "S19 hold unavailable=1\n");
                drop_hold();
                return;
            }
            protected_ranges.push_back(a);
        }
        until_ms = clockms() + 45000;
        fprintf(stderr, "S19 hold spans=%zu bytes=%zu ms=%.3f\n", protected_ranges.size(), total,
                clockms() - t);
    }
    int novelty = 0;
    void protect(int layer, int nt, const int *freq, const int *list, int n) {
        if (!layer && !protected_ranges.empty() && clockms() >= until_ms)
            drop_hold();
        if (!novelty || !revisions || family != 1 || nt <= 6 || nt > 256 || processed[layer] || !ready[0] ||
            !ready[1] || n <= 0 || sysconf(_SC_PAGESIZE) != 4096)
            return;
        processed[layer] = 1;
        int unseen = 0;
        for (int i = 0; i < n; i++)
            unseen += !learned[1].seen[layer * E + list[i]];
        if (unseen < 4 || unseen * 100 < novelty * n)
            return;
        hold_long();
        if (probe[1])
            return;
        const double start = clockms();
        ++layers_aged;
        for (int e = 0; e < E; e++) {
            int j = layer * E + e;
            if (freq[e] || learned[0].seen[j] || !learned[1].seen[j])
                continue;
            const Record &state = cache.slots[layer][e];
            if (state.slot >= 0 && state.resident == 7 && !learned[1].crowded[j])
                continue;
            hint_bytes += release_interior(j);
            ++aged;
        }
        hint_ms += clockms() - start;
    }
    void learn(int which, const Sample &sample) {
        const bool was_ready = ready[which];
        const int old = revisions;
        auto previous = std::unique_ptr<Sample>(revisions ? new Sample(learned[which]) : nullptr);
        learned[which] = sample;
        ready[which] = true;
        allocate();
        if (previous && old == revisions) {
            learned[which] = *previous;
            ready[which] = was_ready;
        }
    }
    void begin(int next, int epoch, bool automatic) {
        if (epoch == last_epoch && next == family)
            return;
        std::lock_guard<std::mutex> lock(cache.mutex);
        drop_hold();
        tried_hold = false;
        finalized = false;
        if (automatic && next == family && now.groups < (family == 1 ? 16 : 32))
            return;
        const int started_revision = revisions;
        if (last_epoch < 0) {
            keep_draft();
            novelty = std::clamp(option("S19_PREFILL_DRIFT", 0), 0, 100);
            enabled = option("S19_ADAPT", 0) != 0;
            percent = std::clamp(option("S19_CODING", 55), 1, 99);
            crowd = std::clamp(option("S19_TILE", 25), 0, 100);
            prefer = std::clamp(option("S19_FREQ", 0), 0, 100);
            refresh = option("S19_REFRESH", 0);
            transfer = option("S19_EAGER", 1);
        }
        if (family >= 0 && now.visits > 0) {
            const double ratio = double(now.hits) / now.visits;
            fprintf(stderr, "S19 observed epoch=%d class=%d steps=%d distinct=%lu hits=%lu hit=%.5f\n",
                    last_epoch, family, now.groups, now.visits, now.hits, ratio);
            if (enabled && now.groups >= 8 &&
                (revisions == 0 || change() || (refresh && ratio < refresh * .01))) {
                // A confirmed short-profile change is charged to a short
                // request. Never put its full migration on a long reply.
                if (novelty && family == 1 && next == 0 && revisions) {
                    pending_code.reset(new Sample(now));
                    fprintf(stderr, "S19 pending code=1\n");
                } else
                    learn(family, now);
            }
        }
        if (next == 1 && pending_code) {
            learn(1, *pending_code);
            pending_code.reset();
        }
        if (aged > 0)
            fprintf(stderr, "S19 early layers=%d aged=%d bytes=%lld ms=%.3f\n", layers_aged, aged, hint_bytes,
                    hint_ms);
        aged = layers_aged = 0;
        hint_ms = 0;
        hint_bytes = 0;
        std::memset(processed, 0, sizeof(processed));
        // Do not reload the previous short-only weights over the candidate
        // workload. One changed window is too little evidence for a refit.
        if (automatic && next != family && revisions && started_revision == revisions &&
            !(novelty && next == 1 && probe[1]))
            fill_gaps(next);
        std::memset(&now, 0, sizeof(now));
        family = next;
        last_epoch = epoch;
    }
};
static WorkingSet ws;
