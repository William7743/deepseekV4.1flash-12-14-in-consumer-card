#include "kv-qk.cuh"
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#define MC(f) do{auto e=(f);if(e!=musaSuccess){fprintf(stderr,"error MUSA %d at %d\n",int(e),__LINE__);exit(2);}}while(0)
extern "C" void ggml_vec_dot_f16_f32(int,float*,size_t,void*,size_t,void*,size_t,int);
extern "C" void ggml_cpu_init();
int main(){
    ggml_cpu_init();
    uint32_t s=3443;
    auto rng=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
    const int H=64*3, M=4096;
    std::vector<float> x(H*512);std::vector<half>b(M*512);
    std::vector<int> inds(3*M);
    std::vector<float> ref(H*M), result(H*M);
    auto fill=[&](half&v){ v=__float2half((int(rng()%16381)-8190)/5011.1f); };
    for(auto&v:b)fill(v);for(auto&v:x)v=(int(rng()%111111)-55555)*.00003f;
    for(int j=0;j<3;j++)for(int i=0;i<M;i++)inds[j*M+i]=i;
    half *bank;float *q;int *ids;float *y;
    MC(musaMalloc((void**)&bank,b.size()*2)); MC(musaMalloc((void**)&q,x.size()*4));
    MC(musaMalloc((void**)&ids,inds.size()*4)); MC(musaMalloc((void**)&y,ref.size()*4));
    MC(musaMemcpy(bank,b.data(),b.size()*2,musaMemcpyHostToDevice));MC(musaMemcpy(q,x.data(),x.size()*4,musaMemcpyHostToDevice));
    for(int w:{128,256,512,1024,2048,4096}){
      std::vector<int> ranks(w*3);
      for(int u=0;u<3;++u)for(int i=0;i<w;i++)ranks[u*w+i]=(i*317+u*13)%w;
      MC(musaMemcpy(ids,ranks.data(),w*3*4,musaMemcpyHostToDevice));
      for(int h=0;h<H;h++)for(int k=0;k<w;k++)ggml_vec_dot_f16_f32(512,&ref[h*w+k],0,b.data()+512*ranks[(h/64)*w+k],0,x.data()+512*h,0,1);
      for(int order : {1,2,4,8}){
         auto go=[&](){
if(order==1)qk_group<1,128><<<dim3(w/4,H/1),128>>>(bank,q,ids,y,64,w);
if(order==2)qk_group<2,128><<<dim3(w/4,H/2),128>>>(bank,q,ids,y,64,w);
if(order==4)qk_group<4,128><<<dim3(w/4,H/4),128>>>(bank,q,ids,y,64,w);
if(order==8)qk_group<8,128><<<dim3(w/4,H/8),128>>>(bank,q,ids,y,64,w);
         };
         go();MC(musaDeviceSynchronize());
         MC(musaMemcpy(result.data(),y,w*H*4,musaMemcpyDeviceToHost));
         int errors=0;double err=0,den=0;
         for(int i=0;i<H*w;i++){errors+=result[i]!=ref[i];err+=pow(double(result[i])-ref[i],2);den+=pow(double(ref[i]),2);}
         double best=1e6;
         for(int s=0;s<3;s++){
            auto start=std::chrono::steady_clock::now();
            for(int i=0;i<9;i++)go();MC(musaDeviceSynchronize());
            best=std::min(best,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/9);
         }
         printf("N%d order%d mismatch=%d/%d rel=%.3g best=%.2fus\n",w,order,errors,H*w,sqrt(err/den),best);fflush(stdout);
      }
    }
    return 0;
}
