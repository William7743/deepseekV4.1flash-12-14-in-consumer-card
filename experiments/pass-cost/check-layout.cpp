// Geometry and suffix recovery checks on a five-layer state fixture.
#include "fixture.hpp"

static void check_layout(llama_model *model,const std::vector<int> &lengths,int salt,bool preserve) {
    constexpr int nv=257;
    require(llama_vocab_n_tokens(llama_model_get_vocab(model))==nv,"state fixture required");
    auto four=context(model,4),five=context(model,5),cross4=context(model,4),cross5=context(model,5);
    auto late=context(model,5);
    std::puts("prefix,undo,layout,prefill_diff,snapshot_equal,cross_4to5,cross_5to4,"
              "kept_diff,kept_max,kept_greedy,pending_diff,followup_rows,followup_diff,max_abs,greedy_diff,poison_diff");
    for(int n:lengths) {
        auto t=prompt(n,17+n+salt);
        llama_memory_clear(llama_get_memory(four.get()),true);
        llama_memory_clear(llama_get_memory(five.get()),true);
        const auto a=run(four,t),b=run(five,t);
        const Bytes before=save(four),expanded=save(five);
        comparison initial;
        initial.add(a,b);
        reset(cross5,before,n);
        reset(cross4,expanded,n);
        const bool to5=save(cross5)==before,to4=save(cross4)==expanded;
        Tokens proposed=prompt(6,35+n+salt);
        proposed[0]=best(a);
        comparison migrated;
        migrated.add(run(cross5,proposed,true),run(four,proposed,true));
        migrated.add(run(cross4,proposed,true),run(five,proposed,true));
        require(to5 && to4 && migrated.changed==0,"cross-depth checkpoint mismatch");
        if(preserve)require(!initial.changed && before==expanded,"different prefill geometry");
        for(int undo=1;undo<=5;undo++){
            const int keep=6-undo;
            reset(five,expanded,n);
            reset(late,expanded,n);
            reset(four,before,n);
            Tokens altered=proposed;
            for(int j=keep;j<6;j++)altered[j]=(altered[j]+37+j)%nv;
            run(five,proposed,true);
            run(late,altered,true);
            run(four,Tokens(proposed.begin(),proposed.begin()+keep),true);
            comparison prefix,history,poison;
            for(int i=0;i<keep;i++){
                auto c=scores(five,i,nv);
                prefix.add(c,scores(four,i,nv));
                poison.add(c,scores(late,i,nv));
            }
            const int correction=best(scores(four,keep-1,nv));
            truncate(five,n+keep);
            truncate(late,n+keep);
            // Regression for an immediate slot switch before the next decode.
            // A pending snapshot must serialize the accepted path.
            auto snap=save(five);
            reset(cross5,snap,n+keep);
            comparison pending;
            for(const auto &block:{Tokens{correction},prompt(5,salt+9),prompt(2,n+41)}) {
                run(five,block,true);
                run(late,block,true);
                run(four,block,true);
                run(cross5,block,true);
                for(int j=0;j<int(block.size());j++){
                    auto z=scores(five,j,nv);
                    history.add(z,scores(four,j,nv));
                    poison.add(z,scores(late,j,nv));
                    pending.add(z,scores(cross5,j,nv));
                }
                require(last(five)==last(four) && last(four)==last(cross5) && last(late)==last(four),"positions");
            }
            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%d,%d,%d,%d,%.9g,%d,%d\n",n,undo,int(preserve),
                        initial.changed,int(before==expanded),int(to5),int(to4),prefix.changed,prefix.peak,prefix.winners,pending.changed,
                        history.all,history.changed,history.peak,history.winners,poison.changed);
            std::fflush(stdout);
            require(poison.changed==0,"rejected input leaked");
            require(!pending.changed,"roundtrip changed suffix");
            if(preserve)require(!prefix.winners && !history.winners,"layout changed greedy winner");
        }
    }
}
int main(int argc,char **argv) {
    try{
        require(argc==3,"provide a shared-tail state model and salt");
        llama_log_set(silent,nullptr);
        auto m=model_from(argv[1]);
        const char *env=std::getenv("S4_LAYOUT_FOUR");
        const bool preserved=env && std::strcmp(env,"1")==0;
        check_layout(m.get(),{1,16,31,32,33,35,36,37,61,64,65,68,69,78,126,127,128,129,
            130,131,132,133,134,135,136,210,243,244,245,255,256,500,511,512,513,514,515,516,517,518,519,700,900},
            std::atoi(argv[2]),preserved);
        return 0;
    }catch(const std::exception &e){
        std::fprintf(stderr,"failed: %s\n",e.what());
        return 2;
    }
}
