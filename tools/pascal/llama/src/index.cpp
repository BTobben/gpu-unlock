#include "llama.h"
#include "ggml-backend.h"
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>
// 3 x 18-bit token IDs with a sentinel 1. No substring hashes or collisions.
int main(int argc,char **argv){
    assert(argc==4);
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file(argv[1],mp);assert(model);
    auto v=llama_model_get_vocab(model);assert(llama_vocab_n_tokens(v)<262144);
    std::vector<std::pair<uint64_t,int>> z;
    std::vector<int> a(32768);
    int sentences=0,nt=0;
    for(int f=2;f<argc;f++){
        std::ifstream in(argv[f]);assert(in);std::string line;
        while(std::getline(in,line))if(line.rfind("# text = ",0)==0){
            int n=llama_tokenize(v,line.data()+9,line.size()-9,a.data(),a.size(),false,false);
            assert(n>=0);nt+=n;sentences++;
            for(int i=1;i<n;i++){
                uint64_t key=1;
                for(int l=1;l<=3&&l<=i;l++){
                    key=(key<<18)|a[i-l];z.emplace_back(key,a[i]);
                }
            }
        }
    }
    std::sort(z.begin(),z.end());FILE *out=fopen("nl.idx","wb");assert(out);int keys=0;
    for(size_t i=0;i<z.size();){
        uint64_t key=z[i].first;int best=-1,count=0,total=0;
        while(i<z.size()&&z[i].first==key){
            auto pair=z[i];int k=0;
            while(i<z.size()&&z[i]==pair){++i;++k;}
            if(k>count){count=k;best=pair.second;}total+=k;
        }
        int values[]={best,count,total};
        fwrite(&key,8,1,out);fwrite(values,4,3,out);++keys;
    }
    assert(!ferror(out));fclose(out);
    printf("sentences=%d tokens=%d keys=%d\n",sentences,nt,keys);
    llama_model_free(model);llama_backend_free();
}
