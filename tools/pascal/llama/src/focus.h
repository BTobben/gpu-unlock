#pragma once
#include <array>
#include <numeric>
#include <cmath>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cstdint>
// Global rank recomputed for the current request. The suffix is treated as
// the query. No dataset vocabulary, answers or position labels are inputs.
struct Rank12 {
    unsigned char tile[131][12]{};
};
inline Rank12 rank12(const int *ids,int n) {
    std::array<double,131> score{};
    int stop=std::max(0,n-256);
    for(int width=1;width<=3;width++){
        std::unordered_map<uint64_t,int> freq;
        auto key=[&](int i){
            uint64_t k=1;
            for(int j=0;j<width;j++)k=(k<<18)|uint64_t(ids[i+j]);
            return k;
        };
        for(int i=std::max(0,n-48);i+width<=n;i++)freq[key(i)]=0;
        for(int i=0;i+width<=stop;i++){
            auto it=freq.find(key(i));if(it!=freq.end())it->second++;
        }
        for(int i=0;i+width<=stop;i++){
            auto it=freq.find(key(i));if(it==freq.end()||it->second>64)continue;
            double w=width*width*std::log((stop+1.)/(it->second+1.))/std::sqrt(double(it->second));
            int t=i/128;score[t]+=w;
            if(t)score[t-1]+=w*.20;
            score[t+1]+=w*.28;
        }
    }
    Rank12 ranks;
    for(int full=64;full<=130;full++){
        std::vector<int> tiles(full-4-14);
        std::iota(tiles.begin(),tiles.end(),4);
        std::partial_sort(tiles.begin(),tiles.begin()+12,tiles.end(),[&](int a,int b){
            return score[a]==score[b]?a>b:score[a]>score[b];
        });
        std::sort(tiles.begin(),tiles.begin()+12);
        for(int i=0;i<12;i++)ranks.tile[full][i]=tiles[i];
    }
    return ranks;
}
