// Offline tests of descriptor remapping, epoch and group guards.
#include <assert.h>
#include <stdio.h>
#include "plan68.h"

static unsigned int state = 130911;
static unsigned int next_value(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static void shuffle(int *a, int n) {
    for (int i = n-1; i > 0; --i) {
        const unsigned j = next_value() % (i+1);
        const int tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

int main(void) {
    int cases=0, values=0;
    for (int n=1; n<=36; n++) for (int cold=1; cold<=n; cold++) for(int round=0;round<16;round++) {
        int all[384], cpu[36], ready[36];
        struct e68_plan p = {0};
        for(int i=0;i<384;i++) all[i]=i;
        shuffle(all,384);
        const int groups=cold+(int)(next_value()%(n-cold+1));
        memcpy(cpu,all,sizeof(int)*groups);
        memcpy(ready,all,sizeof(int)*cold);
        shuffle(cpu,groups); shuffle(ready,cold); shuffle(all,n);
        p.epoch = 1 + next_value()%100000;
        p.layer = (int)(next_value()%40);
        p.gate = &p;
        assert(e68_choose(&p,all,n,ready,cold));
        assert(e68_attach(&p,cpu,groups));
        for(int h=0;h<cold;h++) for(int part=0;part<3;part++) {
            const int id=108+3*h+part, k=3*(384*p.layer+ready[h])+part;
            const int a=e68_dest(&p,id,k,p.epoch);
            assert(a>=0 && a<3*groups && a%3==part && cpu[a/3]==ready[h]);
            assert(e68_dest(&p,id,k+1,p.epoch)<0);
            assert(e68_dest(&p,id,k,p.epoch+1)<0);
            assert(e68_dest(&p,id-108,k,p.epoch)<0);
            ++values;
        }
        assert(!e68_attach(&p,ready,cold-1));
        p.gate=NULL;
        assert(e68_dest(&p,108,3*(384*p.layer+ready[0]),p.epoch)<0);
        ++cases;
    }
    struct e68_plan p={0};
    int all[]={1,2}, repeat[]={1,1}, bad[]={2,384}, other[]={2,3};
    assert(!e68_choose(&p,all,2,bad,2));
    assert(!e68_choose(&p,all,2,other,2));
    assert(!e68_choose(&p,repeat,2,all,2));
    assert(!e68_choose(&p,all,2,repeat,2));
    assert(!e68_choose(&p,all,2,all,0));
    assert(!e68_choose(&p,all,37,all,2));
    assert(e68_choose(&p,all,2,all,2));
    assert(!e68_attach(&p,other,2));
    assert(!e68_attach(&p,repeat,2));
    printf("Checked %d plans and %d projection descriptors.\n",cases,values);
    return 0;
}
