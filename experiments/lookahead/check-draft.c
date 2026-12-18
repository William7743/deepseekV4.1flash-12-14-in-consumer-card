// Replay synthetic MXFP4 projections, including deliberate misalignment.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
extern void ggml_cpu_init(void);
extern float ggml_table_f32_e8m0_half[256];
extern void ggml_vec_dot_mxfp4_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);
#include "s25-draft.h"
static unsigned seed=17031;
static unsigned next_u(void){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static unsigned char w[5120*160*17+64],a[4][160*34+64];
static float ref[4][5120],got[4][5120];
static struct s25_act pack[4*80];
static double us(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec*.001;}
static void reference(int n,int rows,int width,int off) {
    for(int t=0;t<width;t++) for(int i=0;i<rows;i++)
        ggml_vec_dot_mxfp4_q8_0(n,&ref[t][i],0,w+off+i*(n/32)*17,0,a[t]+off,0,1);
}
static int compute(int n,int rows,int width,int off) {
    const int pairs=n/64;
    for(int i=0;i<rows;i+=128){
        float *y[4];
        for(int t=0;t<width;t++){
            if(!s25_pack(pack+t*pairs,a[t]+off,pairs))return 0;
            y[t]=got[t]+i;
        }
        s25_run(w+off+i*34*pairs,pack,y,128,pairs,width);
    }
    return 1;
}
static int differences(int rows,int width){
    int errors=0;
    for(int t=0;t<width;t++)for(int i=0;i<rows;i++)
        if(memcmp(ref[t]+i,got[t]+i,4)){
            if(!errors)fprintf(stderr,"Mismatch %d %d %a %a\n",t,i,ref[t][i],got[t][i]);
            ++errors;
        }
    return errors;
}
int main(void) {
    ggml_cpu_init();
    printf("columns,active,offset,outputs,errors,control_us,test_us,exception\n");
    for(int m=0;m<2;m++)for(int width=1;width<=4;width++)for(int off=0;off<=3;off+=3) {
        const int n=m?2304:5120,rows=m?5120:2304,nb=n/32;
        for(int i=0;i<rows*nb;i++){
            unsigned char *q=w+off+i*17;
            q[0]=i<8?(unsigned)i:109u+next_u()%28;
            for(int b=1;b<=16;b++)q[b]=next_u()&255;
        }
        for(int t=0;t<width;t++)for(int i=0;i<nb;i++){
            unsigned char *q=a[t]+off+i*34;
            uint16_t half=0x2000+(next_u()&0x17ff);
            memcpy(q,&half,2);
            for(int b=2;b<34;b++)q[b]=(unsigned char)((int)(next_u()%255)-127);
        }
        reference(n,rows,width,off);
        if(!compute(n,rows,width,off))abort();
        int errors=differences(rows,width);
        double best[2]={1e12,1e12};
        for(int r=0;r<8;r++) {
            int arm=(r%4==1)||(r%4==2);
            double start=us();
            if(!arm)reference(n,rows,width,off);
            else if(!compute(n,rows,width,off))abort();
            double v=us()-start;
            if(v<best[arm])best[arm]=v;
        }
        errors+=differences(rows,width);
        a[0][off+5]=128;
        int accept=compute(n,rows,width,off);
        if(accept) {
            reference(n,rows,width,off);
            errors+=differences(rows,width);
        }
        printf("%d,%d,%d,%d,%d,%.2f,%.2f,%s\n",n,width,off,rows*width,errors,best[0],best[1],accept?"exact":"fallback");
        fflush(stdout);
        if(errors)return 5;
    }
    return 0;
}
