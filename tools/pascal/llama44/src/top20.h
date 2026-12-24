#pragma once
#include <algorithm>
#include <immintrin.h>
#include <cmath>
#include <limits>
#include "llama.h"

// Keep 41 so a tie at the top-40 boundary is visible. Always fall back on
// coincident top scores or non-finite inputs. No logits are rounded.
static bool exact40(const float *x,int n,llama_token_data *best) {
    if(n<48 || n%8) return false;
    auto better=[](auto a,auto b){return a.logit>b.logit;};
    for(int i=0;i<41;++i){
        if(!std::isfinite(x[i]))return false;
        best[i]={i,x[i],0};
    }
    std::make_heap(best,best+41,better);
    auto add=[&](int i) {
        if(x[i]<=best->logit)return;
        std::pop_heap(best,best+41,better);
        best[40]={i,x[i],0};
        std::push_heap(best,best+41,better);
    };
    for(int i=41;i<48;++i){
        if(!std::isfinite(x[i]))return false;
        add(i);
    }
    __m256 lim=_mm256_set1_ps(std::numeric_limits<float>::max());
    for(int i=48;i<n;i+=8){
        __m256 v=_mm256_loadu_ps(x+i);
        auto mag=_mm256_andnot_ps(_mm256_set1_ps(-0.0f),v);
        if(_mm256_movemask_ps(_mm256_cmp_ps(mag,lim,_CMP_NLE_UQ)))return false;
        unsigned active=_mm256_movemask_ps(_mm256_cmp_ps(v,_mm256_set1_ps(best->logit),_CMP_GT_OQ));
        while(active){
            add(i+__builtin_ctz(active));
            active&=active-1;
        }
    }
    std::sort_heap(best,best+41,better);
    for(int i=1;i<=40;++i)if(best[i-1].logit==best[i].logit)return false;
    return true;
}
