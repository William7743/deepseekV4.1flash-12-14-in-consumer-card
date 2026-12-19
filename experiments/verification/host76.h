#pragma once
#include "panel76.h"
// Private state bound to one active graph. The existing dispatch barrier
// publishes every packed gate/up row and the per-layer switches.
struct workspace76 {
    int active, panels, borrow, fast, audit, mapped;
    int (*open)(const float **,const int *,int,int);
    void (*close)(void);
    const float *addresses[36];
    struct panel76 inputs[6], down[36];
};
static struct workspace76 g76;

static void init76(int positions,int eligible,const unsigned char *act) {
    g76.active=s35.on70 && c70_on("S76_SYNC");
    g76.audit=c70_on("S76_CHECK");
    g76.panels=s35.on70 && s35.pc_pair && c70_on("S76_PANEL");
    g76.mapped=0;
    g76.borrow=eligible && s35.on70 && s35.use70 && c70_on("S76_VIEW") && !getenv("E35_VERIFY");
    if(g76.borrow && !g76.open) {
        const char *path=getenv("S4_HYBRID_LIB");
        void *lib=path ? dlopen(path,RTLD_LOCAL|RTLD_NOW|RTLD_NOLOAD):NULL;
        if(lib) {
            void *o=dlsym(lib,"s76_borrow"),*c=dlsym(lib,"s76_release");
            memcpy(&g76.open,&o,sizeof(o));
            memcpy(&g76.close,&c,sizeof(c));
            dlclose(lib);
        }
    }
    g76.borrow=g76.borrow && g76.open && g76.close;
    if(g76.panels) {
        for(int i=0;i<positions;i++)panel76_pack(g76.inputs+i,act+i*20*292,20);
        if(vclock.active)vclock.prepack+=(unsigned)(positions+s35.pc_host);
    }
}

static void gather76(int positions) {
    if(g76.borrow) {
        for(int i=0;i<6*positions;i++)g76.addresses[i]=s35.result[i];
        g76.mapped=g76.open(g76.addresses,s35.ids,positions,s35.use70);
        if(g76.mapped) {
            if(vclock.active)vclock.flags+=s35.use70;
            if(g76.audit) {
                // Build the old scatter in private rows for independent
                // ordered-reduction checks, including every borrowed value.
                for(int i=0;i<6*positions;i++)if(s35.ids[i]>=0)
                    memcpy(s35.result[i],g76.addresses[i],5120*sizeof(float));
            }
            return;
        }
    }
    s4_hybrid()->complete(s35.result,5120*4,6*5120*4);
}
