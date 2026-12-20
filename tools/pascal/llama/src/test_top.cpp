// CPU regression test of the draft-only AVX reduction. No GGUF required.
#include "llama.h"
#include <cassert>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <random>
#include <immintrin.h>
using T=llama_token;
using Vec=std::vector<T>;
#include "draft16.h"
int main(){
    std::mt19937 rng(61);
    std::vector<float> v(152064,1e9f);
    constexpr int n=151643;
    int tests=0;
    auto check=[&](){
        int winner=-1;
        float a=-INFINITY,b=-INFINITY,gap=0;
        for(int i=0;i<n;i++){
            if(v[i]>a){b=a;a=v[i];winner=i;}
            else if(v[i]>b)b=v[i];
        }
        assert(Draft16::best_id(v.data(),gap)==winner);
        assert(gap==a-b);
        tests++;
    };
    for(int t=0;t<64;t++){
        for(int i=0;i<n;i++)v[i]=(int(rng()%1000000)-500000)*.001f;
        check();
    }
    std::fill_n(v.begin(),n,-3.f);
    check();
    for(int i=0;i<24;i++){
        v[n-1-i]=7;check();
        v[n-9-i]=7;check();
        v[n-1-i]=v[n-9-i]=-3;
    }
    printf("top2_avx = scalar, %d/%d\n",tests,tests);
}
