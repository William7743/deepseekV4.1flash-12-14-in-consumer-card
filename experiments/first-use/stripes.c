// Read-only, independent random extents in one immutable regular file.
// Equal 946-page demand for every striping variant. No global cache flush.
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>
#include <omp.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
enum { pages=946, bytes=pages*4096, reps=48, maxq=12, options=5 };
static int cmp(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static uint64_t instant(void){
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC,&t));
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(int argc,char **argv){
    assert(argc==2);
    int fd=open(argv[1],O_RDONLY|O_CLOEXEC|O_DIRECT);assert(fd>=0);
    struct stat st;
    assert(!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size>(8LL<<30));
    size_t n=bytes*maxq;
    unsigned char *buf=0,*mirror=0;
    assert(posix_memalign((void **)&buf,4096,n)==0);
    assert(posix_memalign((void **)&mirror,4096,n)==0);
    memset(buf,0,n); memset(mirror,0,n);
    unsigned seed=1229;
    int sizes[options]={1,2,3,4,8};
    printf("projections,stripes,median_ms,p90_ms,GB_per_s,verified_bytes\n");
    int widths[]={1,3,6,9,12};
    for(int i=0;i<5;i++){
        int q=widths[i],stop=reps+4;
        double latency[options][reps];
        size_t verified[options]={0};
        for(int r=0;r<stop;r++){
            off_t where[maxq];
            for(int j=0;j<q;j++) where[j]=(off_t)(rand_r(&seed)%(st.st_size/4096-pages-1))*4096;
            for(int k=0;k<options;k++) {
                int id=(k+r)%options,s=sizes[id];
                uint64_t a=instant();
#pragma omp parallel for schedule(dynamic,1) num_threads(14)
                for(int job=0;job<q*s;job++) {
                    int part=job/q,j=job%q;
                    long lo=(pages*part/s)*4096,hi=(pages*(part+1)/s)*4096;
                    ssize_t got;
                    do{got=pread(fd,buf+(size_t)j*bytes+lo,hi-lo,where[j]+lo);}
                    while(got<0&&errno==EINTR);
                    assert(got==hi-lo);
                }
                uint64_t b=instant();
                if(r>=4)latency[id][r-4]=(b-a)*1.e-6;
                if(r<4){
                    if(!k)memcpy(mirror,buf,bytes*q);
                    else{assert(!memcmp(mirror,buf,bytes*q));verified[id]+=bytes*q;}
                    memset(buf,0xff,bytes*q);
                }
            }
        }
        for(int id=0;id<options;id++){
            double* x=latency[id];
            qsort(x,reps,sizeof(double),cmp);
            const double median=(x[23]+x[24])*.5;
            printf("%d,%d,%.6f,%.6f,%.4f,%zu\n",q,sizes[id],median,x[43],q*bytes*1e-6/median,verified[id]);
        }
        fflush(stdout);
    }
    free(buf);free(mirror);close(fd);
}
