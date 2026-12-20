#pragma once
#include <cstring>
#include "focus.h"
static __device__ __constant__ Rank12 deviceRanks12;
// Dense physical KV cache. Only the decode grid is shortened. The final
// (partly padded) tiles remain subject to llama.cpp's original causal mask.
struct Plan12 {
    int full=0,front=0,back=0,step=1,phase=0,count=0;
    __host__ __device__ int source(int i) const {
        if(i<front)return i;
        if(i>=count-back)return full-count+i;
        #ifdef __CUDA_ARCH__
        if(step==0){
            int t=deviceRanks12.tile[full][i-front];
            return t?t:i;
        }
        #endif
        return front+phase+(i-front)*step;
    }
};
inline Plan12 plan12(int tiles,int layer,int mode){
    Plan12 p;p.full=tiles;p.count=tiles;
    if(tiles<64 || layer<0 || layer>=28 || mode==0)return p;
    if((mode==1||mode==3) && (layer<4 || layer>=24 || layer%4==0))return p;
    if(mode==2 && (layer<2 || layer>=26))return p;
    if(mode==3){p.front=4;p.back=14;p.step=0;p.count=30;return p;}
    p.front=mode==1?4:2;
    p.back=mode==1?16:6;
    p.step=mode==1?4:12;
    p.phase=(layer+layer/4)%p.step;
    int interior=tiles-p.front-p.back;
    p.count=p.front+p.back+(interior+p.step-1-p.phase)/p.step;
    return p;
}
