#include "tensor-q2.cuh"
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" void ggml_vec_dot_q2_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_cpu_init();

template <int nb> int verify(int count, int offset) {
    constexpr int nr = 46080 / nb;
    constexpr int items = nr * nb;
    const int nout = count * nr;
    std::vector<Q2> w(items * count);
    std::vector<A> x(nb * count);
    std::vector<float> y(nout), ref(nout);
    uint32_t seed = nb * 101 + count;
    auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (auto &b : w) {
        for (auto &v : b.sc)
            v = random();
        for (auto &v : b.q)
            v = random();
        b.d = __float2half((random() % 19 + 1) * .0007f);
        b.dm = __float2half((random() % 17 + 1) * .0004f);
    }
    for (auto &b : x) {
        b.d = (random() % 26 + 1) * .0004f;
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) {
                int q = int(random() % 255) - 127;
                b.q[j * 16 + k] = q;
                sum += q;
            }
            b.sums[j] = sum;
        }
    }
    // Reverse the slot order, and repeat some activation indices like a gate operation.
    s4q::PageIds ids = {};
    Batch tasks = {};
    for (int i = 0; i < count; i++) {
        ids.v[i] = offset + count - 1 - i;
        int xi = (i + 3) % count;
        if (nb == 20 && count >= 3)
            xi /= 3;
        tasks.r[i] = {ids.v[i], xi};
        for (int r = 0; r < nr; r++)
            ggml_vec_dot_q2_K_q8_K(nb * 256, ref.data() + i * nr + r, 0, w.data() + i * items + r * nb, 0,
                                   x.data() + xi * nb, 0, 1);
    }
    Q2 *in = nullptr;
    A *act = nullptr;
    float *out = nullptr;
    s4q::Tile16 *packed = nullptr;
    CK(musaMalloc((void **)&in, w.size() * sizeof(Q2)));
    CK(musaMalloc((void **)&act, x.size() * sizeof(A)));
    CK(musaMalloc((void **)&packed, size_t(count + offset) * items * 84));
    CK(musaMalloc((void **)&out, size_t(nout) * sizeof(float)));
    CK(musaMemcpy(in, w.data(), w.size() * sizeof(Q2), musaMemcpyHostToDevice));
    CK(musaMemcpy(act, x.data(), x.size() * sizeof(A), musaMemcpyHostToDevice));
    s4q::transform_small<<<dim3(2 * items / 128, count), 128>>>(in, packed, nb, nr, ids);
    CK(musaDeviceSynchronize());
    auto run = [&]() { s4q::tensor16<nb, 128><<<dim3(nr / 64, count), 128>>>(packed, act, out, tasks); };
    run();
    CK(musaDeviceSynchronize());
    CK(musaMemcpy(y.data(), out, nout * sizeof(float), musaMemcpyDeviceToHost));
    int ne = 0;
    for (int j = 0; j < nout; j++)
        if (ref[j] != y[j])
            ne++;
    std::vector<double> samples;
    for (int j = 0; j < 5; j++) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; i++)
            run();
        CK(musaDeviceSynchronize());
        samples.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 32);
    }
    std::sort(samples.begin(), samples.end());
    printf("K=%d outputs=%d slots=%d offset=%d mismatch=%d/%d median=%.2f us\n", nb * 256, nr, count, offset,
           ne, nout, samples[2]);
    fflush(stdout);
    CK(musaFree(out));
    CK(musaFree(in));
    CK(musaFree(packed));
    CK(musaFree(act));
    return ne;
}
int main() {
    ggml_cpu_init();
    int errors = 0;
    for (int n : {1, 3, 6, 9, 11, 12, 18, 21, 32, 36}) {
        errors += verify<9>(n, 0);
        errors += verify<20>(n, 0);
    }
    if (getenv("S4_LARGE_TEST")) {
        errors += verify<9>(3, 1120);
        errors += verify<20>(3, 1120);
    }
    printf("Q2 packed checks: %s\n", errors ? "FAIL" : "PASS");
    return errors != 0;
}
