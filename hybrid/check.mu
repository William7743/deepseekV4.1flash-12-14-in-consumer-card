#include "q2.cuh"

template <typename T> T *copyvec(std::vector<T> &v) {
    T *x = nullptr;
    size_t n = v.size() * sizeof(T);
    CK(musaMalloc((void **)&x, n));
    CK(musaMemcpy(x, v.data(), n, musaMemcpyHostToDevice));
    return x;
}

extern "C" void ggml_vec_dot_q2_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_cpu_init();
template <int nb> void run(int ne, const Q2 *w, const A *x, float *y, const std::vector<float> &ref) {
    constexpr int nr = nPer / 4 / nb;
    Batch which = {};
    for (int i = 0; i < ne; ++i)
        which.r[i] = {i, i};
    auto invoke = [&]() { exact2<nb><<<dim3((nr + 15) / 16, ne), 128>>>(w, x, y, which); };
    invoke();
    CK(musaDeviceSynchronize());
    double best = 1e10;
    for (int j = 0; j < 3; j++) {
        auto t = std::chrono::steady_clock::now();
        for (int u = 0; u < 30; u++)
            invoke();
        CK(musaDeviceSynchronize());
        best = std::min(
            best,
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 30);
    }
    std::vector<float> z(nr * ne);
    CK(musaMemcpy(z.data(), y, z.size() * 4, musaMemcpyDeviceToHost));
    double se = 0, den = 0;
    int neq = 0;
    for (int i = 0; i < nr * ne; i++) {
        se += pow(z[i] - ref[i], 2);
        den += pow(ref[i], 2);
        if (z[i] != ref[i])
            neq++;
    }
    printf("D=%d N=%d E=%d %.2fus %.1fGB/s err=%g unequal=%d/%d\n", nb * 256, nr, ne, best,
           84. * nb * nr * ne / best / 1000, sqrt(se / den), neq, nr * ne);
    fflush(stdout);
    if (neq != 0 || !(sqrt(se / den) < 1e-5))
        exit(4);
}
int main() {
    ggml_cpu_init();
    uint32_t seed = 51;
    auto randb = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (int nb : {9, 20}) {
        int nr = nb == 9 ? 5120 : 2304;
        const int maxe = 18;
        std::vector<Q2> a(nb * nr * maxe);
        std::vector<A> b(nb * maxe);
        std::vector<float> ref(nr * maxe);
        for (auto &v : a) {
            for (auto &s : v.sc)
                s = randb();
            for (auto &q : v.q)
                q = randb();
            v.d = __float2half((randb() % 24 + 1) * .0007f);
            v.dm = __float2half((randb() % 16 + 1) * .001f);
        }
        for (auto &v : b) {
            v.d = (randb() % 33 + 1) * .0005f;
            for (int h = 0; h < 16; h++) {
                int sum = 0;
                for (int j = 0; j < 16; j++) {
                    int val = int(randb() % 255) - 127;
                    v.q[16 * h + j] = val;
                    sum += val;
                }
                v.sums[h] = sum;
            }
        }

        for (int i = 0; i < nr * maxe; i++) {
            ggml_vec_dot_q2_K_q8_K(nb * 256, ref.data() + i, 0, a.data() + i * nb, 0, b.data() + i / nr * nb,
                                   0, 1);
        }
        Q2 *w = copyvec(a);
        A *x = copyvec(b);
        float *y = nullptr;
        CK(musaMalloc((void **)&y, nr * maxe * 4));
        for (int ne : {1, 3, 6, 9, 12, 18}) {
            if (nb == 9)
                run<9>(ne, w, x, y, ref);
            else
                run<20>(ne, w, x, y, ref);
        }
        CK(musaFree(w));
        CK(musaFree(x));
        CK(musaFree(y));
    }
}
