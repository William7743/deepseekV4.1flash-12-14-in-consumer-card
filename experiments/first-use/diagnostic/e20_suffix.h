#pragma once
#include <algorithm>
#include <vector>

// Build a proposal using only this slot's current prompt and already
// verified text. A tie with different continuations is not actionable.
static int e20_copy_suffix(const llama_tokens &p, llama_token latest,
                           int width, int threshold, llama_tokens &out) {
    if (width < 1 || width > 4 || threshold < 4 || threshold > 32 ||
        p.size() > 4096 || int(p.size()) < width + threshold ||
        latest < 0 || !out.empty()) return 0;
    int best = 0, found = -1;
    bool ambiguous = false;
    for (int end=int(p.size())-width; end>=threshold; --end) {
        if (p[end-1] != latest) continue;
        int matched = 1;
        while (matched<32 && matched<end &&
               p[end-1-matched]==p[p.size()-matched]) ++matched;
        if (matched < threshold || matched < best) continue;
        if (matched == best) {
            for (int k=0; k<width; ++k)
                if (p[found+k]!=p[end+k]) ambiguous=true;
        } else {
            best=matched;
            found=end;
            ambiguous=false;
        }
    }
    if (found<0 || ambiguous) return 0;
    for(int k=0;k<width;k++) if(p[found+k]<0)return 0;
    out.assign(p.begin()+found,p.begin()+found+width);
    return best;
}
