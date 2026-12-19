#include "rattle74.h"
#include <cstdlib>
#include <iostream>

#define TEST(x) do { if(!(x)) { std::cerr << "failed line " << __LINE__ << '\n'; return 1; } } while(0)
int main() {
    int checks=0, entries=0;
    for(int price=40;price<=160;price++)for(int reach=0;reach<=1000;reach++) {
        ++entries;
        for(int k: {4,5}) {
            int cut=rt74::hurdle(k,price,reach);
            int scaled=price*((k-1)*1000+reach);
            TEST(1000*(cut-1)<scaled && scaled<=1000*cut);
            for(int p: {0,cut-1,cut,cut+1,reach}) {
                if(p<0 || p>reach)continue;
                const sp73::Choice a=k==5 ? sp73::Choice{5,reach,p,price,1}
                                         : sp73::Choice{4,p,0,100,1};
                const auto d=rt74::choose(a,k==5?1:2,reach,price);
                TEST(d.issued==k-int(1000*p<scaled));
                TEST(rt74::choose(a,0,reach,price).issued==k);
                TEST(rt74::choose(a,3,reach,price).issued==k);
                ++checks;
            }
        }
    }
    for(int v: {-1,0,39,161,9999})TEST(rt74::hurdle(5,v,800)==-1);
    for(int v: {-1,1001,9999})TEST(rt74::hurdle(4,100,v)==-1);
    for(int w=1;w<=5;++w)for(int reason=0;reason<=4;++reason) {
        const sp73::Choice x={w,80,20,100,reason};
        TEST(rt74::choose(x,2,190,100).issued==(reason==1?std::min(w,3):w));
        TEST(rt74::choose(x,1,190,100).issued==(reason==1?std::min(w,4):w));
        TEST(rt74::choose(x,2,60,100).issued==w);
    }
    std::cout << "PASS cells=" << entries << " decisions=" << checks << '\n';
}
