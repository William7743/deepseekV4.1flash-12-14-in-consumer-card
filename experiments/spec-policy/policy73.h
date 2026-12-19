#pragma once
// Prefix scoring for one greedy DSpark client. Scores are a utility estimate,
// never authority to accept a token. Positions are accepted by the target.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sp73 {

struct Choice {
    int width;
    int p4;      // per mille probability of reaching the fourth candidate
    int p5;
    int cost;    // estimated five-vs-four price in per mille
    int reason;  // 0 unmodified, 1 scored, 2 unavailable, 3 fixed, 4 output tail
};

struct Policy {
    int rounds=0, full4=0, reached5=0, won5=0;
    int proposed=0, accepted=0, dropped=0;
    int count[6]={};
    double time[6]={};
    double past[6]={}, opportunities[6]={};
    // Relative priors, positions 3/4/5, damped with actual request timings.
    // Historical width-five passes typically cost about 10% more than four.
    double price(int n) const {
        const double prior[6]={0,0,0,0.91,1.00,1.10};
        const double prior_ms=155.0;
        const double base=(time[4]+6*prior_ms)/(count[4]+6);
        const double estimate=(time[n]+6*prior[n]*prior_ms)/(count[n]+6);
        return n==4 ? 1.0 : n==3 ? std::clamp(estimate/base,0.87,0.98)
                                 : std::clamp(estimate/base,1.04,1.16);
    }

    Choice select(const float *q, int n, int cap, int mode) const {
        if (n<1 || n>5 || cap<1) return {0,0,0,0,2};
        const int limit=std::min(n,cap);
        if (limit<=3) return {limit,0,0,0,4};
        if (mode==2) return {limit,0,0,0,3};
        const double premium=price(5);
        const int extra=int(1000.0*(premium-1.)+0.5);
        if (!q) return {std::min(limit,4),0,0,extra,2};
        double p=1.0, rewards=1.0, best=-1.0;
        int pick=0, p4=0, p5=0;
        for (int k=1;k<=limit;++k) {
            const double x=q[k-1];
            if (!(x>=0 && x<=1))return {std::min(limit,4),0,0,extra,2};
            p*=x;
            if (k==4)p4=int(1000*p+0.5);
            if (k==5)p5=int(1000*p+0.5);
            // Only score prefixes actually seen on prior passes. A shortened
            // block supplies no evidence about its unverified suffix.
            const double weight=opportunities[k];
            const double pred=(8*p+past[k])/(8+weight);
            rewards+=pred;
            if (k<3)continue;
            const double value=rewards/price(k);
            if (value>best+1.0e-8){ best=value;pick=k; }
        }
        return {pick,p4,p5,extra,1};
    }

    bool observe(int width, int kept, int64_t elapsed_us) {
        if (width<1 || width>5 || kept<0 || kept>width || elapsed_us<=0) return false;
        ++rounds;
        proposed+=width; accepted+=kept; dropped+=width-kept;
        full4+=kept>=4;
        reached5+=width==5 && kept>=4;
        won5+=kept==5;
        for (int i=1;i<=5;++i) {
            // Half-life around four complete passes, reset by a new request.
            past[i]=past[i]*0.84+(kept>=i);
            opportunities[i]=opportunities[i]*0.84+(width>=i);
        }
        if(width>=3) {
            ++count[width];
            time[width]+=std::clamp(elapsed_us/1000.0,80.,245.);
        }
        return true;
    }
};

} // namespace sp73
