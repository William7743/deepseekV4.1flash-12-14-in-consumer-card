#include <cassert>
#include <vector>
using llama_token=int;
using llama_tokens=std::vector<int>;
#include "e20_suffix.h"
int main(){
    llama_tokens res;
    llama_tokens v{1,2,3,4,5,6,7,8,9,10,11,12,1,2,3,4,5};
    assert(e20_copy_suffix(v,6,4,7,res)==0 && res.empty());
    assert(e20_copy_suffix(v,6,4,6,res)==6);
    assert((res==llama_tokens{7,8,9,10}));
    assert(e20_copy_suffix(v,6,4,6,res)==0 && res.size()==4);
    res.clear();
    v.insert(v.begin(),{1,2,3,4,5,6,7,8,9,17,29});
    assert(e20_copy_suffix(v,6,4,6,res)==0 && res.empty());
    v[9]=10;
    assert(e20_copy_suffix(v,6,4,6,res)==6);
    res.clear();
    assert(e20_copy_suffix(v,6,5,6,res)==0 && res.empty());
    assert(e20_copy_suffix(v,7,4,6,res)==0 && res.empty());
    v.resize(4097,1);
    assert(e20_copy_suffix(v,1,4,6,res)==0 && res.empty());
}
