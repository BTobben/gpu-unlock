#pragma once
#include "dispatch38.cuh"
#include "aux39.cuh"
namespace d39 {
inline d38::Func select(const char *model,ggml_type type,int k,int r){
    if(!model || strcmp(model,"q4"))return nullptr;
    if(type==GGML_TYPE_Q5_K && k==4096 && r==2560)return aux39::five<2,1,4,1>;
    if(type==GGML_TYPE_Q4_0 && k==2560 && r==1024)return run<80,0,2,1,4,3>;
    if(type==GGML_TYPE_Q4_0 && k==2560 && r==4096)return run<80,4,2,1,2,1>;
    if(type==GGML_TYPE_Q4_0 && k==2560 && r==8192)return run<80,5,2,1,2,1>;
    if(type==GGML_TYPE_Q4_0 && k==2560 && r==9216)return run<80,4,2,1,2,1>;
    if(type==GGML_TYPE_Q4_0 && k==4096 && r==2560)return run<128,9,4,1,2,2>;
    if(type==GGML_TYPE_Q4_0 && k==9216 && r==2560)return run<288,9,4,1,2,2>;
    if(type==GGML_TYPE_Q4_1 && k==9216 && r==2560)return aux39::four<1,4,2,1>;
    return nullptr;
}
}
