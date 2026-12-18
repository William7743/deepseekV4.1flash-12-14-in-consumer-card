#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/mman.h>
#include <time.h>
#include <fcntl.h>
#include <pthread.h>
#include <errno.h>
#include <stdbool.h>
#include <assert.h>
#include <stdatomic.h>
#include <immintrin.h>
#define GGML_ASSERT(c) do {if(!(c)){fprintf(stderr,"check failed %d\n",__LINE__);abort();}}while(0)
#define GGML_ABORT(...) abort()
#define E20_MATRIX 3870720u
#define E20_UNIT (946u*4096u)
static struct {
 void *arena;
 int layer,direct,cap;
 struct {int key;unsigned epoch;uint64_t time;}slot[108];
 unsigned epoch;
 int owner[46080];
 unsigned long long reads,errors;
 const unsigned char *pointer[3][384];
} e20io;
struct e25_entry {unsigned hits,reads,pre,cost;};
static struct{
 struct e25_entry item[46080];
 size_t gen,cross,us,reread;
}e25;
static pthread_mutex_t e20_io_lock=PTHREAD_MUTEX_INITIALIZER;
static inline long long e25_us(void) {
 struct timespec ts;
 clock_gettime(CLOCK_MONOTONIC,&ts);
 return (long long)ts.tv_sec*1000000+ts.tv_nsec/1000;
}
static inline void s51_touch(int key,const struct e25_entry *r){(void)key;(void)r;}
#include "s52-native.h"
static struct {int count;struct {int expert;}groups[36];}s35;
static int delivered[108];
struct ggml_compute_params {int i;};
struct ggml_tensor {int i;};
static void s35_mark(const struct ggml_compute_params *p,const struct ggml_tensor *g,int i) {
 (void)p;(void)g;delivered[i*3+2]++;
}
static void s35_post(int i,int k){delivered[i*3+k]++;}
#include "s52-finish.h"
int main(int argc,char **argv){
 if(argc!=2)return 1;
 int fd=open(argv[1],O_RDONLY|O_DIRECT|O_CLOEXEC);
 struct stat st;
 if(fd<0||fstat(fd,&st)||st.st_size<(32LL<<30))return 2;
 setenv("E52_AIO","1",1);setenv("E52_CHECK","1",1);
 s52_boot();GGML_ASSERT(s52.enabled);
 void *mem=NULL;GGML_ASSERT(!posix_memalign(&mem,4096,24*E20_UNIT));
 e20io.arena=mem;e20io.cap=24;e20io.direct=1;e20io.layer=7;
 static const unsigned char fallback[3]={0};
 printf("kind,cycle,projections,elapsed_us,completed,short_reads,submit_fallbacks,checked_reads\n");
 for(int rep=0;rep<15;rep++){
   int n=1<<((rep%4));int total=n*3;
   s35.count=n;e20io.epoch++;memset(delivered,0,sizeof(delivered));
   long long start=e25_us();int fail=rep==13,refuse=rep==14;
#pragma omp parallel for num_threads(8) schedule(dynamic)
   for(int j=0;j<n;j++){
      int e=13+j;s35.groups[j].expert=e;
      for(int k=0;k<3;++k){
         int a=3*j+k, key=3*(384*e20io.layer+e)+k;
         e20io.slot[a].key=key;e20io.slot[a].epoch=e20io.epoch;
         off_t pos=(fail&&a==0)?(st.st_size+32768):4096ULL*((a*57391u+rep*133133u)%6900000u)+128;
         s52_tag=a;
         bool ok=s52_issue(refuse&&a==0?-1:fd,pos,key,a,fallback,946);
         if(!ok){GGML_ASSERT(refuse&&a==0);delivered[a]++;e20io.pointer[k][e]=fallback;}
         s52_tag=-1;
      }
   }
   while(atomic_load(&s52.active))s52_collect(NULL,NULL);
   long long elapsed=e25_us()-start;
   for(int a=0;a<total;a++){
       int e=13+a/3;
       const unsigned char *dst=e20io.pointer[a%3][e];
       GGML_ASSERT(delivered[a]==1);
       if((fail||refuse)&&a==0){GGML_ASSERT(dst==fallback);continue;}
       off_t off=4096ULL*((a*57391u+rep*133133u)%6900000u);
       GGML_ASSERT(pread(fd,s52.reference,E20_UNIT,off)==E20_UNIT);
       GGML_ASSERT(!memcmp(dst,s52.reference+128,E20_MATRIX));
   }
   printf("%s,%d,%d,%lld,%llu,%llu,%llu,%llu\n",fail?"short":refuse?"refusal":"ok",rep,total,elapsed,
      (unsigned long long)s52.done,(unsigned long long)s52.errors,(unsigned long long)atomic_load(&s52.refused),(unsigned long long)s52.compared);
 }
 GGML_ASSERT(s52.errors==1 && atomic_load(&s52.refused)==1 && (uint64_t)atomic_load(&s52.posted)==s52.done);
 s52_status();
 GGML_ASSERT(!syscall(SYS_io_destroy,s52.ctx));free(mem);free(s52.reference);close(fd);return 0;
}
