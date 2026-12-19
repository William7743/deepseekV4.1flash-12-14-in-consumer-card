#include "policy73.h"
#include "peak73.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {
int checks = 0, peak_cases = 0, mask_cases = 0, cap_cases = 0;
void require(bool ok, const char *what, int line) {
    ++checks;
    if (!ok) {
        std::cerr << "FAIL line " << line << ": " << what << '\n';
        std::exit(1);
    }
}
#define CHECK(x) require((x), #x, __LINE__)

// Independent scalar oracle: any nonfinite input or tied maximum is ambiguous.
int scalar_peak(const float *p, int n) {
    if (!p || n <= 0) return -1;
    int winner = -1;
    bool tied = false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return -1;
        if (winner < 0 || p[i] > p[winner]) {
            winner = i;
            tied = false;
        } else if (p[i] == p[winner]) {
            tied = true;
        }
    }
    return tied ? -1 : winner;
}
void compare_peak(const float *p, int n) {
    ++peak_cases;
    CHECK(sp73::peak(p, n) == scalar_peak(p, n));
}

// Model greedy verification: only the consecutive matching prefix is kept.
int prefix(unsigned mask, int width) {
    int kept = 0;
    while (kept < width && (mask & (1u << kept))) ++kept;
    return kept;
}
void policy_checks() {
    float q[5] = {1, 1, 1, 1, 1};
    for (int width = 1; width <= 5; ++width) {
        for (unsigned mask = 0; mask < (1u << width); ++mask) {
            int expected = width;
            for (int i = 0; i < width; ++i)
                if (!(mask & (1u << i))) { expected = i; break; }
            const int kept = prefix(mask, width);
            CHECK(kept == expected);
            sp73::Policy p;
            CHECK(p.observe(width, kept, 155000));
            CHECK(p.rounds == 1 && p.proposed == width && p.accepted == kept);
            CHECK(p.dropped == width - kept && p.full4 == (kept >= 4));
            CHECK(p.reached5 == (width == 5 && kept >= 4) && p.won5 == (kept == 5));
            for (int i = 1; i <= 5; ++i) {
                CHECK(p.past[i] == (kept >= i));
                CHECK(p.opportunities[i] == (width >= i));
            }
            ++mask_cases;
        }
        for (int cap = 1; cap <= 6; ++cap) {
            sp73::Policy p;
            auto c = p.select(q, width, cap, 2);
            CHECK(c.width == std::min(width, cap));
            CHECK(c.reason == (std::min(width, cap) <= 3 ? 4 : 3));
            c = p.select(q, width, cap, 0);
            CHECK(c.width >= 1 && c.width <= std::min(width, cap));
            ++cap_cases;
        }
    }
    sp73::Policy p;
    CHECK(p.select(q, 0, 5, 0).width == 0);
    CHECK(p.select(q, 6, 5, 0).width == 0);
    CHECK(p.select(q, 5, 0, 0).width == 0);
    CHECK(p.select(nullptr, 5, 5, 0).width == 4);
    CHECK(p.select(nullptr, 5, 5, 0).reason == 2);
    for (float invalid : {-0.01f, 1.01f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        for (int i = 0; i < 5; ++i) {
            q[i] = invalid;
            auto c = p.select(q, 5, 5, 0);
            CHECK(c.width == 4 && c.reason == 2);
            q[i] = 1;
        }
    }
    CHECK(!p.observe(0, 0, 1) && !p.observe(6, 0, 1));
    CHECK(!p.observe(3, -1, 1) && !p.observe(3, 4, 1) && !p.observe(3, 1, 0));
    CHECK(p.rounds == 0);
    // With four certain positions, the fifth must earn the 10% price premium.
    q[4] = 0.49f;
    auto low = p.select(q, 5, 5, 0);
    q[4] = 0.51f;
    auto high = p.select(q, 5, 5, 0);
    CHECK(low.width == 4 && high.width == 5);
    CHECK(low.p4 == 1000 && low.p5 == 490 && low.cost == 100);
    CHECK(high.p4 == 1000 && high.p5 == 510 && high.cost == 100);
    CHECK(p.observe(5, 5, 155000));
    CHECK(p.observe(3, 1, 155000));
    CHECK(std::abs(p.past[5] - 0.84) < 1e-12);
    CHECK(std::abs(p.opportunities[5] - 0.84) < 1e-12);
    p = sp73::Policy{};
    CHECK(p.rounds == 0 && p.count[5] == 0 && p.time[5] == 0);
    CHECK(p.past[5] == 0 && p.opportunities[5] == 0);
    CHECK(p.select(q, 5, 5, 0).width == high.width);
}

void peak_checks() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    compare_peak(nullptr, 4);
    float one = 1;
    compare_peak(&one, 0);
    compare_peak(&one, -1);
    std::mt19937 rng(730073);
    for (int n = 1; n <= 65; ++n) {
        std::vector<float> v(n, -1);
        for (int i = 0; i < n; ++i) {
            v[i] = 2;
            compare_peak(v.data(), n);
            if (n > 1) {
                const int j = (i + 1) % n;
                v[j] = 2;
                compare_peak(v.data(), n);
                v[j] = -1;
            }
            for (float bad : {inf, -inf, nan}) {
                v[i] = bad;
                compare_peak(v.data(), n);
            }
            v[i] = -1;
        }
        v[0] = 0.0f;
        if (n > 1) v[n-1] = -0.0f;
        compare_peak(v.data(), n);
    }
    for (int n : {3, 7, 8, 9, 15, 16, 17, 31, 63, 127, 513, 4097, 129280}) {
        std::vector<float> v(n);
        for (int trial = 0; trial < 12; ++trial) {
            for (float &x : v) x = -float(1 + rng() % 100000);
            v[rng() % n] = 1;
            // Fisher-Yates with fixed engine for reproducible arbitrary positions.
            for (int i = n - 1; i > 0; --i)
                std::swap(v[i], v[rng() % (i + 1)]);
            compare_peak(v.data(), n);
        }
    }
}
} // namespace

int main() {
    policy_checks();
    peak_checks();
    std::cout << "PASS checks=" << checks << " masks=" << mask_cases
              << " caps=" << cap_cases << " peak_cases=" << peak_cases << '\n';
}
