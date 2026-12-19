// Standalone Linux stress test for the helper queue. No model or GPU.
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <stdatomic.h>
#include <time.h>
#include "plan68.h"
#define GGML_ASSERT(x) assert(x)
static struct e68_plan e68;
static _Thread_local int s52_tag=-1;
static atomic_int visits[108];
static unsigned char values[108];
static long long e25_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000LL+t.tv_nsec/1000;
}
static const unsigned char *e20_get(int e,int part) {
    const int i=s52_tag-e68_count;
    assert(i>=0 && i<3*e68.n && part==i%3 && e68.groups[i/3]==e);
    assert(atomic_fetch_add(&visits[i],1)==0);
    values[i]=(unsigned char)(e68.epoch+i);
    return i%4 ? values+i : NULL;
}
#include "submit69.h"

int main(void) {
    int layers=0, jobs=0;
    for(int cycle=0;cycle<4;cycle++) {
        for(int j=0;j<1024;j++) {
            e68.n=1+(j*13)%36;
            e68.epoch=(unsigned)(1+1024*cycle+j);
            e68.gate=&e68;
            for (int h=0; h<e68.n; ++h) e68.groups[h]=(j+2*h)%384;
            for (int i=0;i<108;i++) {
                atomic_store(&visits[i],0);
                e68.result[i]=values+107;
            }
            s69_start();
            assert(s69.live==6);
            s69_join();
            for (int i=0;i<108;i++) {
                assert(atomic_load(&visits[i])==(i<3*e68.n));
                if(i>=3*e68.n)continue;
                assert(e68.result[i]==(i%4 ? values+i : NULL));
                assert(values[i]==(unsigned char)(e68.epoch+i));
                ++jobs;
            }
            ++layers;
        }
        s69_shutdown();
        assert(!s69.running && !s69.live);
    }
    printf("Checked %d epochs, %d descriptors and four helper lifecycles.\n",layers,jobs);
}
