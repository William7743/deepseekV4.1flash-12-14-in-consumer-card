// Exercise the same 32 work units per projection as the short routed path.
// Keep this executable separate from the fixed-affinity single-worker sweep.
#define main pc_unused_single
#include "bench.c"
#undef main
#include <omp.h>

static uint64_t timed_team(int which,const uint8_t *w,const uint8_t *acts,float *out,
                           int matrices,int width,int nb,int shift,int turns) {
    const int rows=nb==20?2304:5120, chunk=rows/32;
    const size_t stride=(size_t)nb*292;
    const size_t mat_bytes=(size_t)rows*nb*84;
    uint64_t start=stamp();
    for(int rep=0;rep<turns;rep++){
#pragma omp parallel for schedule(dynamic,1)
        for(int job=0;job<matrices*32;job++){
            const int matrix=(shift+rep+job/32)%matrices;
            const int r=(job%32)*chunk;
            const uint8_t *x[6]; float *y[6];
            for(int k=0;k<width;k++){
                x[k]=acts+((size_t)matrix*width+k)*stride;
                y[k]=out+((size_t)matrix*width+k)*rows+r;
            }
            const uint8_t *tile=w+(size_t)matrix*mat_bytes+(size_t)r*nb*84;
            if(which)q2_candidate(tile,x,y,chunk,nb,width);
            else q2_reference(tile,x,y,chunk,nb,width);
        }
    }
    uint64_t duration=stamp()-start;
    uint32_t v=0;memcpy(&v,out+shift*width*rows,4);sink^=v;
    return duration;
}
int main(int argc,char **argv) {
    int n=argc>1?atoi(argv[1]):4;
    int reps=argc>2?atoi(argv[2]):12;
    int turns=argc>3?atoi(argv[3]):2;
    if(argc>4)state=(uint32_t)strtoul(argv[4],NULL,10);
    ASSERT(n>0 && n<=32 && reps>0 && reps<=64 && turns>0 && turns<=8 && state);
    omp_set_dynamic(0);
    omp_set_num_threads(n);
    int actual=0;
#pragma omp parallel
    {
#pragma omp single
        actual=omp_get_num_threads();
    }
    ASSERT(actual==n);
    puts("workers,kernel,blocks,rows,width,rep,first,matrices,offset,passes,bytes_each,baseline_ns,candidate_ns");
    const int matrices=16;
    const size_t bytes=3870720;
    uint8_t *memory=alloc_aligned(matrices*bytes+64);
    uint8_t *a=alloc_aligned(matrices*6*20*292);
    float *ref=(float*)alloc_aligned((size_t)matrices*6*5120*4);
    float *test=(float*)alloc_aligned((size_t)matrices*6*5120*4);
    ASSERT(memory && a && ref && test);
    // Shuffle the shape order using the same seed as the data.
    int order[12];for(int i=0;i<12;i++)order[i]=i;
    for(int j=11;j>=1;j--){int k=random_word()%(j+1);int tmp=order[k];order[k]=order[j];order[j]=tmp;}
    for(int cell=0;cell<12;cell++) {
        int id=order[cell],width=1+id%6,nb=(id<6?20:9),rows=(nb==20?2304:5120);
        const size_t size=(size_t)matrices*width*rows*4;
        activate(a,nb,width*matrices,0);
        for(int sub=0;sub<2;sub++){
            const int offset=sub*32;
            uint8_t *w=memory+offset;
            fill(w,bytes*matrices,0);
            memset(ref,0x34,size);memset(test,0x42,size);
            timed_team(0,w,a,ref,matrices,width,nb,0,1);
            timed_team(1,w,a,test,matrices,width,nb,0,1);
            ASSERT(!memcmp(ref,test,size));
            for(int rep=0;rep<reps;rep++){
                int first=(rep+cell+sub)&1;
                uint64_t times[2];
                for(int j=0;j<2;j++){
                    int arm=first^j;
                    times[arm]=timed_team(arm,w,a,arm?test:ref,matrices,width,nb,(rep*5)%matrices,turns);
                }
                ASSERT(!memcmp(ref,test,size) && times[0] && times[1]);
                printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%llu,%llu\n",
                       n,nb==20?"gate":"down",nb,rows,width,rep,first,matrices,
                       offset,turns,bytes,(unsigned long long)times[0],(unsigned long long)times[1]);
            }
            fflush(stdout);
        }
    }
    release_aligned(memory);release_aligned(a);release_aligned(ref);release_aligned(test);
    return 0;
}
