#pragma once
#include "four41.cuh"
#include "dispatch38.cuh"
namespace t41 {
inline d38::Func select(int k,int rows){
    if(k==2560 && rows==1024)return run<80,9,4,1,2>;
    if(k==2560 && rows==4096)return run<80,9,2,1,2>;
    if(k==2560 && rows==8192)return run<80,9,2,1,2>;
    if(k==2560 && rows==9216)return run<80,9,2,1,2>;
    if(k==4096 && rows==2560)return run<128,9,2,1,2>;
    if(k==9216 && rows==2560)return run<288,9,4,1,2>;
    return nullptr;
}
}
