#pragma once
#include <cstddef>
#include <cstdint>
#include <algorithm>

// Prompt lookup for greedy, single-sequence, text-only DSpark verification.
// The caller owns the current prompt, including all previous decoded tokens.
// No token state is retained between invocations.
namespace s4history {
struct proposal {
    size_t start = 0;
    int matched = 0;
    int count = 0;
};

static inline proposal lookup(const int32_t * p, size_t n, int32_t last,
                              int min_match, int cap) {
    proposal best{};
    if (!p || last<0 || min_match<2 || min_match>32 || cap<1 || cap>48 || n<size_t(min_match+1)) return best;
    // Compare previous suffixes ending in the just-decoded token. A tie
    // may propose only the common part of its continuations. Restrict
    // comparisons to recent context and at most 4096 candidate endings.
    size_t begin = n>131072 ? n-131072 : 0;
    int hits=0;
    for(size_t j=n-1;j>begin;) {
        --j;
        if(p[j]!=last || p[j+1]<0)continue;
        if(++hits>4096)break;
        int k=1;
        while(k<32 && j>=size_t(k) && p[j-k]==p[n-k] && p[n-k]>=0)++k;
        if(k<std::max(best.matched,min_match))continue;
        int length=0;
        while(length<cap && j+1+length<n && p[j+1+length]>=0)++length;
        if(k>best.matched){
            best={j+1,k,length};
        } else {
            int common=0;
            while(common<std::min(length,best.count) && p[best.start+common]==p[j+1+common])++common;
            best.count=common;
        }
    }
    // Avoid a one-token replacement of a multi-token neural block.
    if(best.count<std::min(2,cap))return proposal{};
    return best;
}
} // namespace s4history
