#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
static void e20_hint_pages(const void *base,size_t bytes,int expert,size_t part) {(void)base;(void)bytes;(void)expert;(void)part;}
static int pretend_empty(void *a,size_t n,unsigned char *v) {(void)a;memset(v,0,n/4096);return 0;}
#define mincore pretend_empty
#include "s4-direct20.h"
#undef mincore
#include <omp.h>
#include <assert.h>
int main(int argc,char **argv) {
    assert(argc==2);
    int fd=open(argv[1],O_RDONLY);assert(fd>=0);
    struct stat st;assert(!fstat(fd,&st));
    char *p=mmap(NULL,st.st_size,PROT_READ,MAP_SHARED,fd,0);assert(p!=MAP_FAILED);
    e20io.cap=112;e20io.verify=1;
    e20io.arena=mmap(NULL,(size_t)e20io.cap*E20_UNIT,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    assert(e20io.arena!=MAP_FAILED);
    for(int k=0;k<3;k++) {
        e20_bind_matrix(0,k,p+32+4096ULL*(1+384*945*k)+k*60);
        assert(e20io.maps[0][k].fd>=0);
    }
    int n=36;
    for(int b=0;b<6;b++){
        ++e20io.epoch;
        int v[36];
        for (int j=0;j<n;j++)v[j]=((b/2)*n+j)%384;
#pragma omp parallel num_threads(12)
        e20_issue(omp_get_thread_num(),omp_get_num_threads(),v,n);
        for(int k=0;k<3;k++)for(int j=0;j<n;j++) {
            int e=v[j];
            assert(!memcmp(e20io.pointer[k][e],e20io.maps[0][k].data+e*E20_MATRIX,E20_MATRIX));
        }
    }
    assert(e20io.retained==324 && e20io.checked==324 && !e20io.errors);
    assert(!close(e20io.maps[0][2].fd));
    ++e20io.epoch;
    const unsigned char *b=e20_get(201,2);
    assert(e20io.errors==1&&b==e20io.maps[0][2].data+201*E20_MATRIX);
    e20_clear_ring();
    assert(!munmap(p,st.st_size));
    puts("direct compare reuse eviction and fallback passed");
}
