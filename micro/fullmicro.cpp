#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <cstdlib>
#include <algorithm>
int main(int argc, char **argv) {
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu)
        return 1;
    std::mt19937 rng(1214);
    std::uniform_real_distribution<float> u(-1, 1);
    bool good = true;
    int nt = argc > 1 ? atoi(argv[1]) : 1;
    int reps = argc > 2 ? atoi(argv[2]) : 10;
    for (auto d : {std::vector<int>{5120, 2304, 8, 1},
                   {2304, 5120, 8, 6},
                   {1280, 32768, 1, 1},
                   {8192, 5120, 1, 1},
                   {5120, 1280, 1, 1},
                   {5120, 2304, 1, 1},
                   {2304, 5120, 1, 1}}) {
        int D = d[0], N = d[1], E = d[2], M = d[3], K = E == 1 ? 1 : 6;
        auto qt = E > 1 ? GGML_TYPE_Q2_K : GGML_TYPE_Q8_0;
        auto c = ggml_init({8 * 1024 * 1024, nullptr, true});
        auto w = ggml_new_tensor_3d(c, qt, D, N, E);
        auto x = E > 1 ? ggml_new_tensor_3d(c, GGML_TYPE_F32, D, M, nt)
                       : ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nt);
        auto ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, K, nt);
        auto y = E > 1 ? ggml_mul_mat_id(c, w, x, ids) : ggml_mul_mat(c, w, x);
        auto g = ggml_new_graph(c);
        ggml_build_forward_expand(g, y);
        auto buf = ggml_backend_alloc_ctx_tensors(c, gpu);
        if (!buf || !ggml_backend_supports_op(gpu, y)) {
            printf("unsupported %d %d\n", D, N);
            return 2;
        }
        std::vector<float> src(D * N), a(D * M * nt), b(N * K * nt), row(D);
        std::vector<int> idx(K * nt);
        for (int i = 0; i < K * nt; i++)
            idx[i] = E > 1 ? (3 * i + 1) % E : 0;
        for (float &v : a)
            v = u(rng);
        size_t len = ggml_row_size(qt, D);
        std::vector<unsigned char> q(len * N * E);
        for (int e = 0; e < E; e++) {
            for (float &v : src)
                v = u(rng);
            if (ggml_quantize_chunk(qt, src.data(), q.data() + e * N * len, 0, N, D, nullptr) != len * N)
                return 3;
        }
        ggml_backend_tensor_set(ids, idx.data(), 0, idx.size() * 4);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
        ggml_backend_tensor_set(x, a.data(), 0, a.size() * 4);
        auto run = [&]() {
            if (ggml_backend_graph_compute(gpu, g) != GGML_STATUS_SUCCESS)
                exit(4);
        };
        run();
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++)
            run();
        double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / reps;
        ggml_backend_tensor_get(y, b.data(), 0, b.size() * 4);
        auto deq = ggml_get_type_traits(qt)->to_float;
        double err = 0, norm = 0;
        int count = 0;
        for (int i = 0; i < K * nt; i++) {
            for (int r = (i * 17) % 19; r < N; r += 19) {
                deq(q.data() + (idx[i] * N + r) * len, row.data(), D);
                double s = 0;
                for (int j = 0; j < D; j++)
                    s += row[j] * a[(i / K * M + i % M) * D + j];
                err += pow(s - b[N * i + r], 2);
                norm += s * s;
                count++;
            }
        }
        double rel = sqrt(err / norm);
        good = good && (rel < 0.02);
        printf("%s D=%d N=%d K=%d T=%d %.1fus ref_rel=%.8f n=%d\n", ggml_type_name(qt), D, N, K, nt, us, rel,
               count);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    ggml_backend_free(gpu);
    return good ? 0 : 5;
}
