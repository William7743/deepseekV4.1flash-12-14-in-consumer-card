#include <musa_runtime.h>
#include <cstdio>
#include <cstdint>
extern "C" int mt_begin(const char*);
extern "C" void mt_end();
__global__ void plus(int *x){x[threadIdx.x+blockIdx.x*32]++;}
int main(int argc,char**argv){
 if(argc!=2)return 4;
 int *a,buf[4096]={};
 musaStream_t st;
 if(musaStreamCreateWithFlags(&st,musaStreamNonBlocking) || musaMalloc(&a,sizeof(buf)))return 5;
 if(mt_begin(argv[1]))return 6;
 musaMemcpyAsync(a,buf,sizeof(buf),musaMemcpyHostToDevice,st);
 for(int i=0;i<10;++i)plus<<<128,32,0,st>>>(a);
 musaMemcpyAsync(buf,a,sizeof(buf),musaMemcpyDeviceToHost,st);
 musaStreamSynchronize(st);
 mt_end();
 musaFree(a);musaStreamDestroy(st);
 for(int i:buf)if(i!=10)return 7;
 return 0;
}
