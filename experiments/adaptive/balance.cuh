// Balance the two processors over individual observed forward passes.
// This planner uses route counts only. It never stores text or output tokens.
namespace s19balance {
constexpr int layers = 40, experts = 384, all = layers * experts, depth = 160;
// Count only the expert triplets the CPU may actually need. Every tiled
// projection has to remain available even if it also has a device copy.
static bool fits(int cpu_triplets, int64_t projection_bytes, int host_mib) {
    if (cpu_triplets < 0 || cpu_triplets > all || projection_bytes <= 0 || host_mib <= 0)
        return false;
    return int64_t(cpu_triplets) <= ((int64_t(host_mib) << 20) / projection_bytes) / 3;
}
struct Frame {
    uint8_t n[experts];
    int t;
};
struct Trace {
    int counts[layers];
    Frame frames[layers][depth];
    void add(int layer, int t, const int *freq, const int *ids, int n) {
        if (t > 6)
            return;
        Frame &p = frames[layer][counts[layer]++ % depth];
        p.t = t;
        std::memset(p.n, 0, experts);
        for (int i = 0; i < n; i++)
            p.n[ids[i]] = uint8_t(freq[ids[i]]);
    }
};
struct Term {
    int row;
    double cpu, dev;
};
struct Cost {
    double scale, host, gpu;
    double price(double dc, double dd) const {
        const double cpu = host - dc, card = gpu + dd;
        return scale * (std::max(cpu, card) + .02 * cpu);
    }
};
struct Row {
    std::vector<Cost> work;
    std::vector<Term> by[experts];
    double gain[experts] = {};
    int next = -1;
    double value = -1e20;
    bool enabled[experts] = {}, tiled[experts] = {};
    void add(const Trace &a, int l, int weight, double cost, double share) {
        int steps = std::min(a.counts[l], depth);
        if (!steps)
            return;
        for (int b = 0; b < steps; b++) {
            const auto &step = a.frames[l][b];
            int id = int(work.size());
            double host = 0;
            for (int e = 0; e < experts; e++) {
                int count = step.n[e];
                if (!count)
                    continue;
                double w = 1 + share * (count - 1);
                by[e].push_back({id, w, count * cost});
                host += w;
            }
            work.push_back({weight / (double(steps) * std::max(1., host)), host, 0.});
        }
    }
    void update(bool allow_tiled) {
        next = -1;
        value = -1e20;
        for (int j = 0; j < experts; j++) {
            if (!enabled[j] || (tiled[j] && !allow_tiled))
                continue;
            double v = 0;
            for (auto a : by[j]) {
                const auto &row = work[a.row];
                v += row.price(0, 0) - row.price(a.cpu, a.dev);
            }
            // Break equal marginal ties using prior frequency.
            v += gain[j] * 1e-7;
            if (v > value) {
                value = v;
                next = j;
            }
        }
    }
    void admit() {
        enabled[next] = false;
        for (auto a : by[next]) {
            auto &row = work[a.row];
            row.host -= a.cpu;
            row.gpu += a.dev;
        }
    }
};
static std::vector<int> choose(const Trace &a, const Trace &b, const int *tiles, const int *seen,
                               const double *tie, int cap, int weight, int duplicate_limit, double cost0,
                               double cost1, double share) {
    std::vector<Row> rows(layers);
    std::vector<int> result;
    for (int l = 0; l < layers; l++) {
        auto &row = rows[l];
        row.add(a, l, 100 - weight, cost0, share);
        row.add(b, l, weight, cost1, share);
        for (int j = 0; j < experts; j++) {
            row.gain[j] = tie[l * experts + j];
            row.enabled[j] = seen[l * experts + j];
            row.tiled[j] = tiles[l * experts + j];
        }
        row.update(duplicate_limit > 0);
    }
    int duplicates = 0;
    for (int i = 0; i < cap; i++) {
        int which = -1;
        for (int l = 0; l < layers; l++)
            if (rows[l].next >= 0 && (which < 0 || rows[l].value > rows[which].value))
                which = l;
        if (which < 0)
            break;
        auto &best = rows[which];
        bool dup = best.tiled[best.next];
        result.push_back(which * experts + best.next);
        best.admit();
        if (dup)
            duplicates++;
        if (dup && duplicates == duplicate_limit)
            for (auto &row : rows)
                row.update(false);
        else
            best.update(duplicates < duplicate_limit);
    }
    return result;
}
} // namespace s19balance
