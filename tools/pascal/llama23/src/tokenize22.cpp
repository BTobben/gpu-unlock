// Independent CPU-only reference for sizing a question without sending
// that question to the measured server's BPE cache in advance.
#include "llama.h"
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>
int main(int argc,char **argv){
    if(argc!=2)return 2;
    auto params=llama_model_default_params();
    params.vocab_only=true;
    params.n_gpu_layers=0;
    auto model=llama_model_load_from_file(argv[1],params);
    if(!model)return 3;
    auto vocab=llama_model_get_vocab(model);
    uint32_t n=0;
    while(std::cin.read((char*)&n,4)){
        if(n>8000000)return 4;
        std::string s(n,' ');
        if(!std::cin.read(s.data(),n))return 5;
        std::vector<llama_token> ids(n+64);
        int count=llama_tokenize(vocab,s.data(),n,ids.data(),ids.size(),false,true);
        if(count<0)return 6;
        std::cout.write((char*)&count,4).write((char*)ids.data(),4*count).flush();
    }
    llama_model_free(model);
}
