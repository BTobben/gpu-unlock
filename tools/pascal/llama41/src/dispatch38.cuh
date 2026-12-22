#pragma once
namespace d38 {
using Func=void(*)(const void*,const block_q8_1*,float*,int,cudaStream_t);
inline Func select(const char *model,int k,int r){
    if(!model)return nullptr;
    if(k==2560 && r==1024 && !strcmp(model,"q4"))return run<80,0,4,2,1,2>;
    if(k==2560 && r==4096 && !strcmp(model,"q4"))return run<80,2,1,1,4,3>;
    if(k==2560 && r==8192 && !strcmp(model,"q4"))return run<80,1,2,1,2,1>;
    if(k==2560 && r==9216 && !strcmp(model,"q4"))return run<80,0,4,1,2,2>;
    if(k==4096 && r==2560 && !strcmp(model,"q4"))return run<128,0,2,1,2,1>;
    if(k==9216 && r==2560 && !strcmp(model,"q4"))return run<288,2,2,2,2,2>;
    if(k==18944 && r==3584 && !strcmp(model,"q7"))return run<592,2,2,2,2,2>;
    if(k==3584 && r==18944 && !strcmp(model,"q7"))return run<112,0,4,1,2,2>;
    if(k==3584 && r==3584 && !strcmp(model,"q7"))return run<112,1,2,1,2,1>;
    if(k==3584 && r==512 && !strcmp(model,"q7"))return run<112,1,2,2,2,2>;
    if(k==12288 && r==4096 && !strcmp(model,"q9"))return run<384,1,2,2,2,2>;
    if(k==4096 && r==1024 && !strcmp(model,"q9"))return run<128,0,4,2,1,2>;
    if(k==4096 && r==12288 && !strcmp(model,"q9"))return run<128,1,2,1,2,1>;
    if(k==4096 && r==4096 && !strcmp(model,"q9"))return run<128,1,2,1,2,1>;
    if(k==4096 && r==8192 && !strcmp(model,"q9"))return run<128,0,2,1,2,1>;
    return nullptr;
}
}
