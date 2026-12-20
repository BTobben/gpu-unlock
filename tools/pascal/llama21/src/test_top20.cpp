#include "top20.h"
#include <vector>
#include <random>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>

static bool verify(const std::vector<float> &row) {
    llama_token_data result[41];
    if(!exact40(row.data(),int(row.size()),result))return false;
    std::vector<llama_token_data> ref(row.size());
    for(size_t j=0;j<row.size();++j)ref[j]={int(j),row[j],0};
    std::partial_sort(ref.begin(),ref.begin()+40,ref.end(),[](auto a,auto b){return a.logit>b.logit;});
    for(int j=0;j<40;++j)
        if(result[j].id!=ref[j].id||std::memcmp(&result[j].logit,&ref[j].logit,sizeof(float)))throw std::runtime_error("top 40 mismatch");
    return true;
}
int main(int argc,char **argv){
    std::mt19937 gen(20);
    std::vector<float> v(8192);
    for(int i=0;i<100;++i){
        for(int j=0;j<int(v.size());++j)v[j]=float(j)-4000.0f;
        std::shuffle(v.begin(),v.end(),gen);
        if(!verify(v))return 1;
    }
    for(int j=0;j<int(v.size());++j)v[j]=float(j);
    v[0]=v[v.size()-40];if(verify(v))return 2;
    v[0]=v.back();if(verify(v))return 3;
    v[0]=-1;v[640]=NAN;if(verify(v))return 4;
    v[640]=-INFINITY;if(verify(v))return 5;
    v[640]=INFINITY;if(verify(v))return 6;
    if(argc==1){std::cout<<"100 permutations, cutoff tie, winner tie, NaN and both infinities passed\n";return 0;}
    if(argc!=4)return 7;
    std::ifstream in(argv[1],std::ios::binary);
    if(!in)return 8;
    v.resize(std::stoi(argv[2]));
    int seen=0,used=0;
    while(in.read(reinterpret_cast<char*>(v.data()),v.size()*4)){
        used+=verify(v);++seen;
    }
    if(!in.eof()||in.gcount()||seen!=std::stoi(argv[3]))return 9;
    std::cout<<argv[1]<<" rows="<<seen<<" exact="<<used<<" fallback="<<(seen-used)<<" mismatches=0\n";
}
