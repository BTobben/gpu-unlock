#pragma once
namespace h37 {
using Func=void(*)(const void*,const block_q8_1*,float*,int,cudaStream_t);
struct Choice {const char *name;Func run;};
inline Choice select(const char *model,int k,int r){
    if(!model)return {};
    if(k==2048 && r==65536 && !strcmp(model,"lfm25"))return {"2222",run<8,2,2,2,2>};
    if(k==2048 && r==128000 && !strcmp(model,"lfm3"))return {"2811",run<8,2,8,1,1>};
    if(k==1024 && r==248320 && !strcmp(model,"q08"))return {"2424",run<4,2,4,2,4>};
    if(k==2048 && r==248320 && !strcmp(model,"q25"))return {"2222",run<8,2,2,2,2>};
    if(k==2560 && r==248320 && !strcmp(model,"q4"))return {"2811",run<10,2,8,1,1>};
    if(k==2560 && r==248320 && !strcmp(model,"k4"))return {"2811",run<10,2,8,1,1>};
    if(k==2560 && r==248320 && !strcmp(model,"k5"))return {"2811",run<10,2,8,1,1>};
    if(k==3584 && r==152064 && !strcmp(model,"q7"))return {"2414",run<14,2,4,1,4>};
    if(k==4096 && r==248320 && !strcmp(model,"q9"))return {"2414",run<16,2,4,1,4>};
    return {};
}
}
