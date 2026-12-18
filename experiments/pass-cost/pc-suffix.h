#pragma once

#include "llama.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Experimental, single-stream DSV4.1 target and DSpark draft only. The
// server still takes its ordinary checkpoint before evaluating a long block.
namespace pc_suffix {
static inline bool enabled(const char *name) {
    const char *v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}

static inline bool matches(llama_context *c, const char *key, const char *value) {
    char b[64] = {};
    int n = llama_model_meta_val_str(llama_get_model(c),key,b,sizeof(b));
    return n > 0 && n < int(sizeof(b)) && std::strcmp(b,value)==0;
}

// Each position we keep was accepted by the ordinary sampler. Neither
// the anchor nor the correction counts as an accepted draft. A five-token
// rejection still needs the checkpoint because the target has four planes.
static inline int trim(llama_context *target, llama_context *draft, llama_seq_id id,
                       int pending_end, int before, int n, int rejected) {
    if (!target || !draft || target==draft || id!=0 ||
        n!=5 || rejected<1 || rejected>4 || before<0 ||
        pending_end<=n || pending_end-1-before!=n+1 ||
        llama_n_rs_seq(target)!=4 || llama_n_rs_seq(draft)!=0 ||
        llama_n_ubatch(target)<6 || llama_n_ubatch(draft)<6 ||
        !matches(target,"general.architecture","deepseek41") ||
        !matches(draft,"general.architecture","dflash") ||
        !matches(draft,"dflash.sample_from_anchor","true"))return -1;
    const auto a=llama_get_memory(target), b=llama_get_memory(draft);
    if (!a || !b || llama_memory_seq_pos_max(a,id)!=pending_end-1 ||
        llama_memory_seq_pos_max(b,id)!=pending_end-1)return -1;
    const int cut=pending_end-rejected;
    // Each call is checked. On failure the caller keeps the saved checkpoint
    // branch, including its draft truncation and sampler reset. A successful
    // trim is single-use. Never call the joint seq_rm a second time.
    if (!llama_memory_seq_rm(b,id,cut,-1) ||
        !llama_memory_seq_rm(a,id,cut,-1))return -1;
    return cut;
}
} // namespace pc_suffix
