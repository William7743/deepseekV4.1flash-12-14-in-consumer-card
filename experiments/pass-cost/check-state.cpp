#include "fixture.hpp"

static Logits feed_prompt(const Context &c,const Tokens &t) {
    Logits v;
    // Keep each input batch within the configured physical ubatch.
    for(size_t begin=0;begin<t.size();begin+=512) {
        size_t end=std::min(begin+512,t.size());
        v=run(c,Tokens(t.begin()+begin,t.begin()+end));
    }
    return v;
}
static void exercise(llama_model *model,const std::vector<int>& lengths,int salt) {
    const auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    auto start=context(model,4);
    auto fast=context(model,4),clean=context(model,4),altered=context(model,4),replay=context(model,4);
    const int nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(nv==257,"use the state fixture");
    std::puts("prefix,undo,prefix_rows,prefix_values_changed,post_rows,post_values_changed,"
              "changed_suffix_values_changed,ref_values_changed,ref_max_abs,ref_greedy_changes,"
              "checked_full_rejection,checked_stacked_rejection");
    for(int n:lengths) {
        llama_memory_clear(llama_get_memory(start.get()),true);
        const auto out=feed_prompt(start,prompt(n,n+17+salt));
        const auto pre=save(start);
        Tokens accepted{best(out)};
        for(int k=1;k<6;k++) {
            auto y=run(start,{accepted.back()});
            accepted.push_back(best(y));
        }
        for(int undo=1;undo<=4;undo++) {
            const int keep=6-undo;
            for(const Context *c:{&fast,&clean,&altered,&replay})reset(*c,pre,n);
            const auto checkpoint=save(replay,flags);
            auto proposed=accepted;
            auto other=accepted;
            // Two different rejected suffixes, both wrong at their first position.
            for(int k=keep;k<6;++k) {
                proposed[k]=(accepted[k]+1+7*k)%nv;
                other[k]=(accepted[k]+119-3*k)%nv;
            }
            run(fast,proposed,true);run(replay,proposed,true);
            run(altered,other,true);
            Tokens prefix(proposed.begin(),proposed.begin()+keep);
            run(clean,prefix,true);
            comparison direct,corr,stable,ref;
            for(int i=0;i<keep;i++) {
                const auto proposed_scores=scores(fast,i,nv);
                direct.add(proposed_scores,scores(clean,i,nv));
                require(best(proposed_scores)==accepted[i+1],"greedy prefix diverged");
            }
            const int next=best(scores(fast,keep-1,nv));
            require(next!=proposed[keep] && next!=other[keep],"not a rejection");
            // The six inputs are one target anchor and five candidates.
            // Removing all five candidates must fail without changing the end.
            const bool full_refused=!llama_memory_seq_rm(llama_get_memory(altered.get()),0,n+1,-1);
            require(full_refused && last(altered)==n+5,"unsafe over-trim");
            truncate(fast,n+keep);
            truncate(altered,n+keep);
            const bool stacked_refused=!llama_memory_seq_rm(llama_get_memory(altered.get()),0,n+keep-1,-1);
            require(stacked_refused && last(altered)==n+keep-1,"stacked rollback");
            restore(replay,checkpoint,flags);
            truncate(replay,n);
            prefix.push_back(next);
            auto r=run(replay,prefix,true);
            const std::vector<Tokens> stream={{next},prompt(1,n+3+salt),prompt(3,n+8+salt),
                                              prompt(5,n+99+salt),prompt(6,n+50+salt)};
            for(size_t turn=0;turn<stream.size();turn++) {
                const auto &block=stream[turn];
                run(fast,block,true);
                run(clean,block,true);
                run(altered,block,true);
                if(turn>0)run(replay,block,true);
                for(int i=0;i<int(block.size());i++) {
                    auto v=scores(fast,i,nv);
                    corr.add(v,scores(clean,i,nv));
                    stable.add(v,scores(altered,i,nv));
                    ref.add(v,turn?scores(replay,i,nv):r);
                }
                require(last(fast)==last(clean) && last(fast)==last(altered) &&
                        last(fast)==last(replay),"cursor mismatch");
            }
            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%d,%d,%d\n",n,undo,direct.all,
                        direct.changed,corr.all,corr.changed,stable.changed,
                        ref.changed,ref.peak,ref.winners,int(full_refused),int(stacked_refused));
            std::fflush(stdout);
            require(!direct.changed && !corr.changed && !stable.changed,"invalid cache reuse");
            require(!ref.winners,"replay changed greedy token");
        }
    }
}
int main(int argc,char **argv) {
    try {
        require(argc==3,"pass the state fixture and a small integer salt");
        llama_log_set(silent,nullptr);
        int salt=std::atoi(argv[2]);
        require(salt>=0 && salt<=65535,"invalid salt");
        auto model=model_from(argv[1]);
        exercise(model.get(),{1,2,7,15,16,17,31,32,33,61,78,126,127,128,129,131,132,133,135,
                              243,244,255,256,257,500,510,511,512,513,688,900},salt);
        return 0;
    }catch(const std::exception &e) {
        std::fprintf(stderr,"failed: %s\n",e.what());
        return 2;
    }
}
