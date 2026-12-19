#pragma once
#include "policy73.h"
#include "threshold74.inc"  // checked bytes from the Rattle generator
#include <cstdio>

namespace rt74 {
static_assert(sizeof(surcharge74) == 121u*1001u, "incomplete Rattle table");

// Adding proposal k costs 'premium' per mille above the previous width.
// An upper bound on previous progress is (k-1) + reach[k-1] / 1000.
// Nonnegative scores are rounded to per mille before the comparison.
inline int hurdle(int k, int premium, int reach) {
    if ((k!=4 && k!=5) || premium<40 || premium>160 || reach<0 || reach>1000)
        return -1;
    const auto i=static_cast<unsigned>((premium-40)*1001+reach);
    return (k-1)*premium+surcharge74[i];
}

struct Decision {
    int issued, cut5, cut4;
};

// Never lengthen a prefix. The caller keeps the target sampler and rollback.
inline Decision choose(const sp73::Choice &in, int mode, int p3, int price4) {
    const Decision original={in.width,0,0};
    if((mode!=1 && mode!=2) || in.reason!=1 || in.width<4 || in.width>5 ||
       in.p5<0 || in.p5>in.p4 || in.p4>p3 || p3>1000) return original;
    auto out=original;
    if(in.width==5) {
        out.cut5=hurdle(5,in.cost,in.p4);
        if(out.cut5<0)return original;
        if(in.p5<out.cut5)out.issued=4;
    }
    if(mode==2 && out.issued==4) {
        out.cut4=hurdle(4,price4,p3);
        if(out.cut4<0)return original;
        if(in.p4<out.cut4)out.issued=3;
    }
    return out;
}

inline void apply(sp73::Choice &in, const sp73::Policy &online, const float *q,
                  int built, int mode, bool trace) {
    if(!mode || !q || built<4 || built>5 || in.reason!=1 || in.width<4)return;
    // Policy::select checked finiteness and the [0,1] range for this prefix.
    const int p3=int(1000.0*(double(q[0])*q[1]*q[2])+0.5);
    const int price4=std::clamp(int(1000.0*(1.0/online.price(3)-1)+0.5),40,160);
    const auto out=choose(in,mode,p3,price4);
    if(trace)std::fprintf(stderr,
        "D74 step=%d rule=%d prior=%d p3=%d price4=%d cut5=%d cut4=%d issue=%d\n",
        online.rounds+1,mode,in.width,p3,price4,out.cut5,out.cut4,out.issued);
    in.width=out.issued;
}
} // namespace rt74
