#pragma once
// The pinned Linux libstdc++ uses one heap replacement for each element
// strictly above the current cutoff. A cutoff can only rise. Re-test every
// flagged element in its original order to preserve all tie decisions.
#if defined(__GLIBCXX__) && defined(__AVX512F__)
static inline void s4_cutoff_topk(const float *src, int32_t *heap, int n, int k) {
    struct Greater {
        const float *v;
        bool operator()(int32_t a, int32_t b) const { return v[a] > v[b]; }
    };
    const Greater compare{src};
    auto iter = __gnu_cxx::__ops::__iter_comp_iter(compare);
    for (int j = 0; j < k; j++)
        heap[j] = j;
    std::make_heap(heap, heap + k, compare);
    int i = k;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m512 cutoff = _mm512_set1_ps(src[*heap]);
        uint32_t pass = _mm512_cmp_ps_mask(v, cutoff, _CMP_GT_OQ);
        while (pass) {
            int32_t j = i + __builtin_ctz(pass);
            if (compare(j, heap[0]))
                std::__pop_heap(heap, heap + k, &j, iter);
            pass &= pass - 1;
        }
    }
    for (; i < n; i++) {
        int32_t j = i;
        if (compare(j, heap[0]))
            std::__pop_heap(heap, heap + k, &j, iter);
    }
    std::sort_heap(heap, heap + k, compare);
}
#endif
