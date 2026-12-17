#include "s4-embed-rows.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
template<int Bytes, int Ways> bool check() {
    // Many collisions and exact repeats. The same numeric index can point
    // at either immutable backing file. Verify every byte under contention.
    s4_embedding::Rows<Bytes,16,Ways> rows;
    std::vector<unsigned char> data(Bytes*1024);
    for(size_t i=0;i<data.size();i++)data[i]=uint8_t((i/Bytes)*31+i*13+(i/Bytes)/256);
    std::atomic<int> failed{0};
    std::vector<std::thread> jobs;
    for(unsigned id=0;id<14;id++){
        jobs.emplace_back([id,&rows,&data,&failed] {
            for(int i=0;i<12000;i++){
                int j=(i*719+id*97)%1024;
                if(i%3==0)j=i%8;
                const auto *item=data.data()+j*Bytes;
                for(int k=0;k<2;k++)
                    rows.read(item,j%512,[&](const void*p){
                        if(std::memcmp(p,item,Bytes))++failed;
                    });
            }
        });
    }
    for(auto &j:jobs)j.join();
    std::printf("width=%d ways=%d calls=336000 failures=%d\n",Bytes,Ways,failed.load());
    return !failed;
}
int main(){return !(check<144,4>() && check<5440,4>() && check<144,8>() && check<5440,8>());}
