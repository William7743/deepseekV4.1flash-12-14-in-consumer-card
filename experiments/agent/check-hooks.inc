// Append to the CPU ops.cpp in a disposable test build only.
extern "C" __attribute__((visibility("default")))
int s4_check_sparse(int impl, ggml_tensor *dst, int ith, int nth, void *mem, size_t nmem) {
    ggml_compute_params p {};
    p.ith=ith; p.nth=nth; p.wdata=mem; p.wsize=nmem;
    if (impl && s4_sparse::run(&p,dst)) return 1;
    const auto n=dst->ne[2];
    for (int h=ith; h<64; h+=nth)
        ggml_compute_forward_flash_attn_ext_tiled(&p,dst,h*n,h*n+n);
    return 1;
}
extern "C" __attribute__((visibility("default")))
int s4_index_check(int impl, ggml_tensor *dst, int ith, int nth, void *mem, size_t nmem) {
    ggml_compute_params p {};
    p.ith=ith; p.nth=nth; p.wdata=mem; p.wsize=nmem;
    if (impl) return s4_decode_index(&p,dst);
    ggml_compute_forward_lightning_indexer(&p,dst);
    return 1;
}
