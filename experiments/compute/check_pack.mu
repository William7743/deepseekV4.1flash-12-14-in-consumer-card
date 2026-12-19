// Compare device bytes against independent scalar libm and Q8_K computations.
#include "../hybrid/q2.cuh"
#include "pack70.cuh"
#include <random>
#include <algorithm>
static A reference(const float *gate,const float *up) {
    float v[256],peak=0;
    A out={};
    for(int i=0;i<256;i++) {
        const float g=std::min(gate[i],10.f);
        const float u=std::clamp(up[i],-10.f,10.f);
        v[i]=g/(1.f+expf(-g))*u;
        if(fabsf(v[i])>fabsf(peak))peak=v[i];
    }
    if(peak!=0){
        const float mult=-127.f/peak;
        out.d=1.f/mult;
        for(int i=0;i<256;i++){
            const int q=std::min(127,int(nearbyintf(v[i]*mult)));
            out.q[i]=(int8_t)q;
            out.sums[i/16]+=q;
        }
    }
    return out;
}
int main(){
    const int M=36, n=M*2304;
    std::mt19937 rng(720713);
    std::vector<float> src(2*n);
    std::vector<A> dst(M*9);
    float *x=nullptr; A *y=nullptr;
    CK(musaMalloc((void**)&x,sizeof(float)*src.size()));
    CK(musaMalloc((void**)&y,sizeof(A)*dst.size()));
    int rows=0, bad=0,scale=0,quant=0;
    for(int rep=0;rep<128;rep++) {
        const int t=1+(rep*7+35)%M;
        const int count=t*2304;
        for(int j=0;j<2*count;++j)src[j]=(int32_t)rng()*(rep%3?0x1p-29f:0x1p-27f);
        for(int j=0;j<256;j++) src[j]=0.f;
        for(int j=256;j<512;j++){src[j]=2.f;src[count+j]=j==256?-5.f:5.f;}
        src[512]=-91.f;src[513]=-0.f;
        CK(musaMemcpy(x,src.data(),sizeof(float)*2*count,musaMemcpyHostToDevice));
        c70_pack<<<t*9,256>>>(x,y,t);
        CK(musaGetLastError());
        CK(musaMemcpy(dst.data(),y,t*9*sizeof(A),musaMemcpyDeviceToHost));
        for(int j=0;j<t*9;j++) {
            const auto ref=reference(src.data()+256*j,src.data()+count+256*j);
            const A &z=dst[j];
            if(std::memcmp(&z,&ref,sizeof(A))) {
                if(bad++<3)std::printf("rep=%d block=%d d=%a ref=%a\n",rep,j,z.d,ref.d);
                scale+=z.d!=ref.d;
                quant+=(std::memcmp(z.q,ref.q,256)!=0);
            }
        }
        rows+=t;
    }
    std::printf("C70 GPU blocks=%d bytes=%zu failures=%d scales=%d quants=%d\n",
                rows*9,rows*9*sizeof(A),bad,scale,quant);
    CK(musaFree(x)); CK(musaFree(y));
    return bad?1:0;
}
