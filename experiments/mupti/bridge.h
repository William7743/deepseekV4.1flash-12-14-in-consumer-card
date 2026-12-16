#pragma once
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int mt_id=0,mt_nr=0;
static FILE *mt_cpu;
static int (*mt_start)(const char*);
static uint64_t (*mt_clock)(void);
static void (*mt_stop)(void);

// Diagnostic build only. One slot, one lead thread. Toggle at graph boundaries.
static void mt_set(int id){
    if(id==mt_id)return;
    if(mt_id){
        mt_stop();
        fclose(mt_cpu);
        mt_id=mt_nr=0;
        mt_cpu=NULL;
    }
    if(!id)return;
    const char *dir=getenv("T70_MUPTI_DIR");
    if(!dir)abort();
    char path[1024];
    if(!mt_start){
        snprintf(path,sizeof(path),"%s/librecord.so",dir);
        void *h=dlopen(path,RTLD_NOW|RTLD_LOCAL);
        if(!h){fprintf(stderr,"record load failed %s\n",dlerror());abort();}
        void *symbol=dlsym(h,"mt_begin");
        _Static_assert(sizeof(symbol)==sizeof(mt_start) && sizeof(symbol)==sizeof(mt_clock) &&
                       sizeof(symbol)==sizeof(mt_stop), "unsupported dlsym pointer size");
        memcpy(&mt_start,&symbol,sizeof(mt_start));
        symbol=dlsym(h,"mt_end");
        memcpy(&mt_stop,&symbol,sizeof(mt_stop));
        symbol=dlsym(h,"mt_stamp");
        memcpy(&mt_clock,&symbol,sizeof(mt_clock));
        if(!mt_start||!mt_stop||!mt_clock)abort();
    }
    snprintf(path,sizeof(path),"%s/run-%d.gpu.tsv",dir,id);
    if(mt_start(path))abort();
    snprintf(path,sizeof(path),"%s/run-%d.cpu.tsv",dir,id);
    mt_cpu=fopen(path,"wx");if(!mt_cpu)abort();
    mt_id=id;
}
