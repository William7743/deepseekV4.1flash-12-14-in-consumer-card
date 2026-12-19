#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "s4-many.h"
#include "pc-kernel.h"
#include "panel76.h"

enum { TILES=8, MAX_ROWS=160, ITERATIONS=20 };
static unsigned char weights[TILES][MAX_ROWS*20*84];
static unsigned char acts[6][20*292];
static struct panel76 packed[6];
static float reference[TILES][6][MAX_ROWS], result[TILES][6][MAX_ROWS];
static uint32_t state=729317271;

static uint32_t sample(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void make_inputs(int rows,int blocks) {
    for(int t=0;t<TILES;t++)for(int i=0;i<rows*blocks;i++) {
        unsigned char *w=weights[t]+i*84;
        for(int j=0;j<80;j++)w[j]=(unsigned char)sample();
        for(int j=0;j<2;j++) {
            uint16_t scale=(uint16_t)(0x2800u+(sample()%0x1800u));
            memcpy(w+80+2*j,&scale,2);
        }
    }
    for(int c=0;c<6;c++)for(int b=0;b<blocks;b++) {
        unsigned char *a=acts[c]+b*292;
        const float scale=(float)(sample()%1024+1)/65536.0f;
        memcpy(a,&scale,4);
        for(int g=0;g<16;g++) {
            int16_t sum=0;
            for(int j=0;j<16;j++) {
                int x=(int)(sample()%256)-128;
                a[4+16*g+j]=(unsigned char)x;
                sum+=x;
            }
            memcpy(a+260+2*g,&sum,2);
        }
    }
}

static double elapsed(clock_t start) {
    return 1000.0*(double)(clock()-start)/CLOCKS_PER_SEC;
}

static int test(int rows,int blocks,int width) {
    const unsigned char *x[6];
    const struct panel76 *panels[6];
    float *out[TILES][6],*ref[TILES][6];
    for(int c=0;c<width;c++) {
        x[c]=acts[c];
        panels[c]=&packed[c];
        panel76_pack(&packed[c],x[c],blocks);
        for(int t=0;t<TILES;t++) {
            out[t][c]=result[t][c];
            ref[t][c]=reference[t][c];
        }
    }
    for(int t=0;t<TILES;t++) {
        pc_many(weights[t],x,ref[t],rows,blocks,width);
        panel76_many(weights[t],panels,out[t],rows,blocks,width);
        for(int c=0;c<width;c++)if(memcmp(ref[t][c],out[t][c],rows*sizeof(float))) {
            for(int r=0;r<rows;r++)if(memcmp(ref[t][c]+r,out[t][c]+r,sizeof(float))) {
                fprintf(stderr,"mismatch: blocks=%d width=%d tile=%d column=%d row=%d %a %a\n",
                        blocks,width,t,c,r,ref[t][c][r],out[t][c][r]);
                return 1;
            }
        }
    }
    clock_t start=clock();
    for(int n=0;n<ITERATIONS;n++)for(int t=0;t<TILES;t++)
        pc_many(weights[t],x,ref[t],rows,blocks,width);
    double old_ms=elapsed(start);
    start=clock();
    for(int n=0;n<ITERATIONS;n++) {
        for(int c=0;c<width;c++)panel76_pack(&packed[c],x[c],blocks);
        for(int t=0;t<TILES;t++)panel76_many(weights[t],panels,out[t],rows,blocks,width);
    }
    double new_ms=elapsed(start);
    printf("rows=%d blocks=%d width=%d exact pc=%.3f ms panel=%.3f ms\n",
           rows,blocks,width,old_ms,new_ms);
    return 0;
}

int main(void) {
    for(int blocks=9;blocks<=20;blocks+=11) {
        int rows=blocks==9?160:72;
        make_inputs(rows,blocks);
        for(int width=1;width<=6;width++)if(test(rows,blocks,width))return 1;
    }
    return 0;
}
