// Build with the standard C++17 host compiler. No GPU or model files needed.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>
#include "balance.cuh"

using namespace s19balance;
static Trace left{}, right{};
static int tiles[all]={}, seen[all]={};
static double ties[all]={};
int main() {
    // Same host budget as the deployment. The last fitting triplet and
    // the first non-fitting triplet must never round to the same decision.
    constexpr int64_t projection=3870720;
    constexpr int host=81920;
    constexpr int last=(int64_t(host)<<20)/(3*projection);
    assert(fits(7151,projection,host) && fits(7217,projection,host));
    assert(fits(last,projection,host) && !fits(last+1,projection,host));
    assert(!fits(-1,projection,host) && !fits(all,projection,host));
    assert(!fits(1,0,host) && !fits(1,projection,-1));
    std::puts("expert memory guard checked");
    // Bounded traces, count repeated assignments, ignore large prefill.
    for (int l=0;l<layers;++l) {
        for (int step=0;step<depth+13;step++) {
            int freq[experts]={};
            int a[3]={0,1,2+step%32};
            int b[3]={0,34,35+step%32};
            for(int i=0;i<3;i++){
                seen[l*experts+a[i]]=seen[l*experts+b[i]]=1;
                freq[a[i]]=freq[b[i]]=i==0?3:1;
            }
            left.add(l,1,freq,a,3);
            right.add(l,1,freq,b,3);
            left.add(l,55,freq,b,3);
        }
        tiles[l*experts]=1;
        assert(left.counts[l]==depth+13);
        assert(left.frames[l][0].n[0]==3 && left.frames[l][0].n[2]==1);
    }
    auto plan=[](int budget,int weight) {
        return choose(left,right,tiles,seen,ties,240,weight,budget,.41,.36,.30);
    };
    for(int limit : {0,1,5,12,40}) {
        auto result=plan(limit,55);
        assert(result==plan(limit,55));
        assert(result.size()==240);
        assert(std::set<int>(result.begin(),result.end()).size()==result.size());
        int n=0;
        for(int idx:result) {
            assert(idx>=0 && idx<all && seen[idx]);
            n+=tiles[idx];
        }
        assert(n<=limit);
    }
    auto for_left=plan(0,1), for_right=plan(0,99);
    assert(for_left!=for_right);
    assert(for_left.front()==1 && for_right.front()==34);
    std::puts("boundaries, reproducibility, budgets, weighting and ring wrap passed");
}
