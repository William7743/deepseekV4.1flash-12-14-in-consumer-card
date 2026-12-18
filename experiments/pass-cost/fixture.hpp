#pragma once
// Synthetic state regression. Run on an isolated CPU build of pinned llama.cpp.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>
#include <utility>

using Tokens = std::vector<llama_token>;
using Logits = std::vector<float>;
using Bytes = std::vector<uint8_t>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static Context context(llama_model *model, int depth) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 1024;
    p.n_seq_max = 1;
    p.n_batch = 1024;
    p.n_ubatch = 512;
    p.n_rs_seq = depth;
    p.n_threads = 1;
    p.n_threads_batch = 1;
    p.offload_kqv = false;
    p.op_offload = false;
    p.kv_unified = false;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    Context ctx(llama_init_from_model(model, p), llama_free);
    require(ctx && int(llama_n_rs_seq(ctx.get())) == depth, "bad context");
    return ctx;
}
static int last(const Context &ctx) {
    return llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0);
}
static Logits run(const Context &ctx, const Tokens &tokens, bool all=false) {
    int size = int(tokens.size()), pos = last(ctx)+1;
    require(size >= 1 && size <= 1024,"bad batch");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> b(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(b!=nullptr,"batch allocation");
    for(int i=0;i<size;++i) {
        const llama_pos cursor=pos+i;
        require(llama_batch_ext_add_token(b.get(),0,tokens[i])==i &&
                llama_batch_ext_set_pos(b.get(),i,&cursor) &&
                llama_batch_ext_set_output_logits(b.get(),i,all || i==size-1),"position or token");
    }
    require(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b.get())==0 && last(ctx)==pos+size-1,"decode or position failed");
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx.get())));
    auto *r=llama_get_logits_ith(ctx.get(),size-1);
    require(r && nv>0,"empty output");
    Logits out(r,r+nv);
    for (float f : out) require(std::isfinite(f),"nonfinite logits");
    return out;
}
static Bytes save(const Context &ctx, llama_state_seq_flags flags=LLAMA_STATE_SEQ_FLAGS_NONE){
    const size_t n=llama_state_seq_get_size_ext(ctx.get(),0,flags);
    Bytes b(n);
    require(n>0 && llama_state_seq_get_data_ext(ctx.get(),b.data(),n,0,flags)==n,"save state");
    return b;
}
static void restore(const Context &ctx, const Bytes &data, llama_state_seq_flags flags=LLAMA_STATE_SEQ_FLAGS_NONE){
    require(llama_state_seq_set_data_ext(ctx.get(),data.data(),data.size(),0,flags)==data.size(),"restore state");
}
static Tokens prompt(int n, int salt=1) {
    Tokens t(n);
    for(int i=0;i<n;i++)t[i]=1+(i*53+i*i*31+salt*13)%255;
    return t;
}
static int best(const Logits &logits) {
    return int(std::max_element(logits.begin(),logits.end())-logits.begin());
}
static Model model_from(const char *path) {
    llama_backend_init();
    llama_model_params p=llama_model_default_params();
    p.n_gpu_layers=0;
    Model m(llama_model_load_from_file(path,p),llama_model_free);
    require(m!=nullptr,"model load");
    return m;
}
struct comparison {
    int exact=0, all=0, changed=0, winners=0;
    double peak=0;
    void add(const Logits &a,const Logits &b){
        require(a.size()==b.size() && !a.empty(),"shape mismatch");
        ++all;
        bool matched=true;
        winners+=best(a)!=best(b);
        for(size_t j=0;j<a.size();++j) {
            peak=std::max(peak,std::abs(double(a[j])-b[j]));
            if(std::memcmp(&a[j],&b[j],sizeof(float))) {matched=false;++changed;}
        }
        if(matched)++exact;
    }
};
static Logits scores(const Context &c,int idx,int nv) {
    const auto *p=llama_get_logits_ith(c.get(),idx);
    require(p!=nullptr,"missing verification logits");
    for(int i=0;i<nv;++i) require(std::isfinite(p[i]),"nonfinite logit");
    return {p,p+nv};
}
static void silent(enum ggml_log_level level,const char *s,void *) {
    if(level>=GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);
}
static void truncate(const Context &c,int after) {
    require(llama_memory_seq_rm(llama_get_memory(c.get()),0,after,-1),"rollback failed");
    require(last(c)==after-1,"wrong end after rollback");
}
static void reset(const Context &c,const Bytes &prefix,int n) {
    llama_memory_clear(llama_get_memory(c.get()),true);
    restore(c,prefix);
    require(last(c)==n-1,"bad prefix after restoration");
}
