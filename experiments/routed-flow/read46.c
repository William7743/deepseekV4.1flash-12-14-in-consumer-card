#define _GNU_SOURCE
#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>
#include <omp.h>
#include <sys/stat.h>
static uint64_t now(void){
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(int argc, char **argv){
 if(argc!=2)return 1;
 int fd=open(argv[1],O_DIRECT|O_RDONLY|O_CLOEXEC);struct stat st;
 if(fd<0||fstat(fd,&st)||st.st_size<(32LL<<30))return 2;
 const size_t span=946*4096;
 unsigned char *a=NULL,*b=NULL;
 if(posix_memalign((void**)&a,4096,9*span)||posix_memalign((void**)&b,4096,9*span))return 3;
 memset(a,1,9*span);memset(b,1,9*span);
 printf("groups,trial,parts,elapsed_us\n");
 for(int nr=1;nr<=3;nr++)for(int i=0;i<16;i++){
    off_t off[9];
    for(int j=0;j<3*nr;++j)off[j]=((long long)((j*8381051u+i*189733u+11u*nr)%7000000))*4096;
    for(int trial=0;trial<4;trial++){
        int p=1+(i+trial)%4;
        uint64_t start=now();
        int n=3*nr;
        int nt=p*n>15?15:p*n;
#pragma omp parallel for num_threads(nt) schedule(dynamic,1)
        for(int j=0;j<p*n;++j){
            int k=j/p,r=j%p;size_t first=946*r/p*4096,len=946*(r+1)/p*4096-first;
            void *dst=(trial?b:a)+k*span+first;
            ssize_t z;
            do{z=pread(fd,dst,len,off[k]+first);}while(z<0&&errno==EINTR);
            if(z!=(ssize_t)len)abort();
        }
        double t=(double)(now()-start)*1e-3;
        if(trial&&memcmp(a,b,n*span))return 4;
        printf("%d,%d,%d,%.3f\n",nr,i,p,t);
    }
 }
 close(fd);
 return 0;
}
