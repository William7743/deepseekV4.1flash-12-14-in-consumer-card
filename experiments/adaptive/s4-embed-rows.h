#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Private single-model process, read-only, unchanging GGUF buffers.
// Cache the original quantized weight rows, never any outputs or token streams.
// Keep identity and replacement under the same set lock. Each call uses
// the unmodified ggml conversion, including in the eviction path.
namespace s4_embedding {
template <int Bytes, int SetCount, int Ways=8> class Rows {
    static_assert((SetCount & (SetCount-1)) == 0);
    struct Set {
        std::mutex guard;
        const void *keys[Ways] = {};
        alignas(64) unsigned char weights[Ways][Bytes];
        unsigned int clock=0;
    };
    Set sets[SetCount];
public:
    bool has(const void *address,int64_t index) {
        const uint32_t key=uint32_t(uint64_t(index)*UINT64_C(0x9e3779b97f4a7c15)>>32);
        auto &bucket=sets[key&(SetCount-1)];
        std::lock_guard<std::mutex> lock(bucket.guard);
        for(int i=0;i<Ways;i++)if(bucket.keys[i]==address)return true;
        return false;
    }
    template<class Read>
    void read(const void *address, int64_t index, Read consume) {
        const uint32_t key=uint32_t(uint64_t(index)*UINT64_C(0x9e3779b97f4a7c15)>>32);
        auto &bucket=sets[key&(SetCount-1)];
        std::lock_guard<std::mutex> lock(bucket.guard);
        for(int i=0;i<Ways;i++) {
            if(bucket.keys[i]!=address) continue;
            consume(bucket.weights[i]);
            return;
        }
        const unsigned target=bucket.clock++ % Ways;
        std::memcpy(bucket.weights[target],address,Bytes);
        bucket.keys[target]=address;
        consume(bucket.weights[target]);
    }
};
}
