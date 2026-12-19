"""Build opt-in DSpark scheduling and greedy rank selection on the pinned stack."""
from pathlib import Path
import argparse
import hashlib

HERE=Path(__file__).resolve().parent


def once(s, old, new):
    if s.count(old)!=1:
        raise ValueError("expected exactly one "+old[:69])
    return s.replace(old,new)


def schedule(s, fixture=False):
    if fixture:
        # In the local toy server no MUSA placement callback exists. Notify
        # only the request-local scheduler, using the actual prompt length.
        s=once(s,"#include <dlfcn.h>", "")
        a=s.index("    using Notify=void(*)(int);")
        b=s.index("    const int selected = input_tokens",a)
        s=s[:a]+"    auto notify=[](int) {};\n"+s[b:]
        s=once(s,"        // the markov context draws:",
                "        s4_dispatch_start((int)prompt.size(),(int)n_seq);\n        // the markov context draws:")
    s=once(s,"struct Controller38 {","struct Controller38 {")  # pinned confidence overlay
    s=once(s,'#include <cstdint>','''#include "schedule73.h"
namespace sp73 { State state; }
#include <cstdint>''')
    s=once(s,"    policy38=Controller38{};",'''    policy38=Controller38{};
    sp73::state.reset(selected!=0);''')
    s=once(s,"                        if(policy38.extend())n_draft=5;",'''                        auto &m=sp73::state;
                        m.armed=false;
                        if(dp.temp==0.f && !dp.result_q && !has_markov_context &&
                           params.p_min==0.f && params.n_max==5 && seq_id==0) m.open(dp.n_max);
                        if(m.armed && m.mode) {
                            n_draft=std::min(5,m.cap);
                        } else if(policy38.extend())n_draft=5;''')
    s=once(s,"            if(policy38.policy==3 && !sampled[seq_id] && n_block_tokens==5 && sample_from_anchor &&",
           '''            auto &m=sp73::state;
            if(m.armed && m.mode && !sampled[seq_id] && sample_from_anchor) {
                const float *scores=llama_get_embeddings_nextn(ctx_dft);
                float prob[5]={};
                if(scores) for(int j=0;j<n_block_tokens;++j)prob[j]=scores[size_t(beg+j)*n_embd_dec];
                m.decision=m.online.select(scores?prob:nullptr,n_block_tokens,m.cap,m.mode);
                n_emit53=m.decision.width;
                if(policy38.active==5 && n_emit53<5)--policy38.fifth;
                policy38.active=n_emit53;
            } else if(policy38.policy==3 && !sampled[seq_id] && n_block_tokens==5 && sample_from_anchor &&''')
    a=s.index("            for (int32_t i = i_draft_beg; i < n_emit53; ++i) {")
    b=s.index("            if (result.size() < (size_t) params.n_min)",a)
    body=s[a:b]
    body=once(body,"                common_sampler_sample(smpl, ctx_dft, idx, true);",'''                const llama_token quick=m.armed && m.fast ? sp73::winner(ctx_dft,idx) : LLAMA_TOKEN_NULL;
                if(m.armed){++m.draft_seen; m.draft_fast+=quick!=LLAMA_TOKEN_NULL;}
                if(quick!=LLAMA_TOKEN_NULL && !m.audit) {
                    common_sampler_accept(smpl,quick,true);
                    result.push_back(quick);
                    continue;
                }
                common_sampler_sample(smpl, ctx_dft, idx, true);''')
    body=once(body,"                const llama_token id = cur_p->data[0].id;",'''                const llama_token id = cur_p->data[0].id;
                if(quick!=LLAMA_TOKEN_NULL) {
                    if(quick!=id)GGML_ABORT("D73 draft check failed");
                    ++m.verified;
                }''')
    before='''            if(m.armed) {
                m.generated=n_block_tokens;
                if(!m.mode) m.decision.width=std::min(n_emit53,m.cap);
                GGML_ASSERT(m.decision.width>=1 && m.decision.width<=m.cap &&
                            m.decision.width<=n_block_tokens && n_block_tokens<=5);
            }
            const int64_t draft_start73=m.armed?ggml_time_us():0;
'''
    after='''            if(m.armed) {
                m.after=ggml_time_us();
                m.sampling_d=m.after-draft_start73;
            }
'''
    s=s[:a]+before+body+after+s[b:]
    s=once(s,"        policy38.accept(n_accepted);",'''        sp73::state.finish(n_accepted);
        policy38.accept(n_accepted);''')
    return s


def sampling(s):
    a=s.index("std::vector<llama_token> common_sampler_sample_and_accept_n(")
    b=s.index("static float prob_of(",a)
    body=s[a:b]
    target="common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first)"
    if body.count(target)!=2:
        raise ValueError("unknown acceptance loop")
    body=body.replace(target,"sp73_target(gsmpl,ctx,idxs[i],grammar_first)")
    return s[:a]+'#include "verify73.h"\n'+body+s[b:]


def install(src, fixture=False):
    src=Path(src)
    updates={}
    for name,fn in [("speculative.cpp",lambda text:schedule(text,fixture)),("sampling.cpp",sampling)]:
        p=src/name
        if p.is_symlink():
            raise ValueError("use a private copy of the tree")
        text=p.read_text(encoding="utf8")
        if 'schedule73.h' in text or 'verify73.h' in text:
            raise ValueError("already installed")
        updates[p]=fn(text).encode()
    for name in ("verify73.h","peak73.h","schedule73.h","policy73.h"):
        if (src/name).exists() or (src/name).is_symlink():raise FileExistsError(name)
        updates[src/name]=(HERE/name).read_bytes().replace(b"\r\n",b"\n")
    for p,body in updates.items():
        p.write_bytes(body)
        print(p.name,hashlib.sha256(body).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("common",type=Path)
    cli.add_argument("--fixture",action="store_true",help="only for the standalone CPU fixture")
    args=cli.parse_args()
    install(args.common,args.fixture)
