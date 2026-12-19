#pragma once
#include "policy73.h"
#include "peak73.h"
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Private to this single-slot process. Never use for parallel requests.
namespace sp73 {
inline bool enabled(const char *name) {
    const char *v=std::getenv(name);
    return v && !std::strcmp(v,"1");
}
struct State {
    Policy online;
    Choice decision{};
    int mode=0, generated=0, cap=0, verified=0;
    int draft_fast=0, target_fast=0, draft_seen=0, target_seen=0;
    bool trace=false, fast=false, audit=false, armed=false;
    int64_t start=0, after=0, sampling_d=0, sampling_t=0;

    void reset(bool short_prompt) {
        *this=State{};
        if (!short_prompt)return;
        const char *v=std::getenv("S73_MODE");
        mode=v && !std::strcmp(v,"1") ? 1 : v && !std::strcmp(v,"2") ? 2 : 0;
        trace=enabled("S73_TRACE");
        fast=enabled("S73_PICK");
        audit=fast && enabled("S73_CHECK");
    }
    void open(int room) {
        armed=mode || trace || fast;
        generated=0;
        cap=std::min(5,room>0?room:5);
        decision={};
        draft_fast=target_fast=draft_seen=target_seen=verified=0;
        sampling_d=sampling_t=after=0;
        start=armed ? ggml_time_us():0;
    }
    void finish(int kept) {
        if(!armed)return;
        armed=false;
        const int64_t stop=ggml_time_us();
        if(after<start || decision.width<1 || !online.observe(decision.width,kept,stop-start))return;
        if(trace)std::fprintf(stderr,
            "D73 step=%d mode=%d built=%d room=%d issue=%d kept=%d p4=%d p5=%d premium=%d reason=%d "
            "draft_us=%lld verify_us=%lld ds_us=%lld ts_us=%lld df=%d dn=%d tf=%d tn=%d checked=%d\n",
            online.rounds,mode,generated,cap,decision.width,kept,decision.p4,decision.p5,decision.cost,decision.reason,
            (long long)(after-start),(long long)(stop-after),(long long)sampling_d,(long long)sampling_t,
            draft_fast,draft_seen,target_fast,target_seen,verified);
    }
};
extern State state;

// A raw, unique maximum can be used only if suppression cannot change it.
// A backend sampler, unavailable logits or ambiguous rank falls through.
inline llama_token winner(llama_context *ctx,int idx) {
    llama_synchronize(ctx);
    if (llama_get_sampled_token_ith(ctx,idx)!=LLAMA_TOKEN_NULL ||
        llama_get_sampled_probs_ith(ctx,idx) || llama_get_sampled_logits_ith(ctx,idx))return LLAMA_TOKEN_NULL;
    const auto *vocab=llama_model_get_vocab(llama_get_model(ctx));
    const float *logits=llama_get_logits_ith(ctx,idx);
    const int id=peak(logits,llama_vocab_n_tokens(vocab));
    if(id<0)return LLAMA_TOKEN_NULL;
    int32_t size=0;
    const auto *skip=llama_vocab_get_suppress_tokens(vocab,&size);
    for(int32_t i=0;i<size;++i) if(skip[i]==id)return LLAMA_TOKEN_NULL;
    return id;
}
} // namespace sp73
