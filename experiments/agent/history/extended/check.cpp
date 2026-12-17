#include "s4-history.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using sequence = std::vector<int32_t>;

// Exhaustive reference for short histories containing ordinary text tokens.
static sequence reference(const sequence &p, int32_t last, int min, int cap) {
    sequence full=p;
    full.push_back(last);
    for (int k=std::min<int>(32,p.size());k>=min;--k) {
        sequence agreed;
        bool first=true;
        for (size_t i=0;i+size_t(k)<p.size();++i) {
            if (!std::equal(full.end()-k,full.end(),p.begin()+i))continue;
            sequence part(p.begin()+i+k, p.begin()+std::min(p.size(),i+k+cap));
            if (first) {
                agreed=part;
                first=false;
            } else {
                size_t j=0;
                while(j<std::min(part.size(),agreed.size()) && part[j]==agreed[j])++j;
                agreed.resize(j);
            }
        }
        if (!first) {
            if (agreed.size()<size_t(std::min(2,cap)))agreed.clear();
            return agreed;
        }
    }
    return {};
}
static sequence run(const sequence &p, int32_t last, int m, int c) {
    auto h=s4history::lookup(p.data(),p.size(),last,m,c);
    assert(h.start<=p.size() && h.count>=0 && h.start+h.count<=p.size());
    if(h.count)assert(h.matched>=m && h.count<=c);
    return sequence(p.begin()+h.start,p.begin()+h.start+h.count);
}
int main() {
    assert(run({1,2,3,7,8,9,1,2},3,3,4)==sequence({7,8,9,1}));
    assert(run({1,2,3,7,8,9,1,2,-2},3,3,4).empty());
    assert(run({1,2,3,7,8,-1,1,2},3,3,4)==sequence({7,8}));
    assert(run({1,2,3,7,8,9,1,2,3,7,8,1,1,2},3,3,4)==sequence({7,8}));
    assert(run({1,2,3,7,8,9,1,2,3,7,0,6,1,2},3,3,4).empty());
    assert(run({1,2,3,7,8,9,1,2},3,3,0).empty());
    assert(run({1,2,3,7,8,9,1,2},3,3,49).empty());
    assert(run({1,2,3,7,8,9,1,2},3,1,4).empty());
    assert(run({},3,2,3).empty());
    sequence big(1048576,0);
    big[0]=1;big[1]=2;big[2]=3;
    big[big.size()-2]=1;big.back()=2;
    assert(run(big,3,3,4).empty());
    big[big.size()-99]=1;big[big.size()-98]=2;big[big.size()-97]=3;
    assert(run(big,3,3,4)==sequence(4,0));
    std::mt19937 gen(1214);
    int found=0;
    for (int i=0;i<20000;++i) {
        sequence p(gen()%128);
        int size=2+gen()%8;
        for (auto &v:p)v=gen()%size;
        int m=2+gen()%7,c=1+gen()%48,last=gen()%size;
        auto got=run(p,last,m,c);
        assert(got==reference(p,last,m,c));
        found+=!got.empty();
    }
    std::printf("20000 randomized checks, %d nonempty proposals\n",found);
}
