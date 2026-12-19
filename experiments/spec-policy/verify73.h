#pragma once
#include "schedule73.h"
// Only called by deterministic target verification. All acceptance, EOG,
// rollback and correction code stays at the original call sites.
static bool sp73_stateless(const common_sampler *s) {
    const auto &p=s->params;
    if(s->grmr || s->rbudget || p.backend_sampling || p.reasoning_control ||
       p.temp!=0.f || p.dynatemp_range!=0.f || p.n_probs || p.mirostat ||
       p.penalty_repeat!=1.f || p.penalty_freq!=0.f || p.penalty_present!=0.f ||
       p.dry_multiplier!=0.f || p.xtc_probability!=0.f || p.typ_p!=1.f ||
       p.top_n_sigma>=0.f || p.adaptive_target>=0.f ||
       !(p.top_p>0.f && p.top_p<=1.f) || !(p.min_p>=0.f && p.min_p<1.f) ||
       p.samplers.empty() || p.samplers.back()!=COMMON_SAMPLER_TYPE_TEMPERATURE) return false;
    // A hard ban cannot make an allowed unique maximum lose. Any finite
    // adjustment, or a banned winner, still needs the original sampler.
    for(const auto &bias:p.logit_bias)
        if(bias.bias!=-std::numeric_limits<float>::infinity())return false;
    for(auto kind:p.samplers) {
        switch(kind) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
            case COMMON_SAMPLER_TYPE_DRY:
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
            case COMMON_SAMPLER_TYPE_TOP_K:
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
            case COMMON_SAMPLER_TYPE_TOP_P:
            case COMMON_SAMPLER_TYPE_MIN_P:
            case COMMON_SAMPLER_TYPE_XTC:
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                break;
            default:return false;
        }
    }
    return true;
}

static llama_token sp73_target(common_sampler *s, llama_context *ctx, int idx, bool grammar_first) {
    auto &m=sp73::state;
    if(!m.armed)return common_sampler_sample(s,ctx,idx,grammar_first);
    const int64_t begin=ggml_time_us();
    llama_token quick=m.fast && sp73_stateless(s) ? sp73::winner(ctx,idx) : LLAMA_TOKEN_NULL;
    if(quick!=LLAMA_TOKEN_NULL) {
        if(s->params.ignore_eos && llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx)),quick))
            quick=LLAMA_TOKEN_NULL;
        for(const auto &bias:s->params.logit_bias)
            if(bias.token==quick)quick=LLAMA_TOKEN_NULL;
    }
    llama_token token=quick;
    if(quick==LLAMA_TOKEN_NULL || m.audit) {
        token=common_sampler_sample(s,ctx,idx,grammar_first);
        if(quick!=LLAMA_TOKEN_NULL) {
            if(token!=quick)GGML_ABORT("D73 target check failed");
            ++m.verified;
        }
    } else {
        // No N-best, grammar or probabilistic outputs were requested. Avoid
        // leaving a stale probability table from the previous decision.
        s->cur.resize(1);
        s->cur[0]={token,llama_get_logits_ith(ctx,idx)[token],1.f};
        s->cur_p={s->cur.data(),1,0,true};
    }
    ++m.target_seen;
    m.target_fast+=quick!=LLAMA_TOKEN_NULL;
    m.sampling_t+=ggml_time_us()-begin;
    return token;
}
