#pragma once
#include "k36.cuh"
namespace k36 {
using Fn=void(*)(const void*,const void*,const block_q8_1*,float*,int,cudaStream_t);
struct Plan {int bytes;Fn run;};
template<bool Five,int K,int W,int G,int R,int U,int Bytes>
void invoke(const void *src,const void *table,const block_q8_1 *x,float *y,int rows,cudaStream_t st){
    static_assert(Bytes==0 || Bytes==16 || Bytes==20 || Bytes==-1);
    if constexpr(Bytes==0 || Bytes==-1)
        k35::run<Five,K,1,W,G,R,Bytes==-1,U>(Bytes==-1?table:src,x,y,rows,8*K,st);
    else run<Five,K,W,G,R,U,Bytes==20>(src,table,x,y,rows,st);
}
template<bool Five>
void prepare(const void *src,void *dst,int blocks,int bytes,cudaStream_t st){
#ifdef PORT36
    k35::pack<Five>(src,dst,blocks,st);
#else
    if(bytes==16)pack<Five,false>(src,dst,blocks,st);
    else if(bytes==20)pack<Five,true>(src,dst,blocks,st);
    else abort();
#endif
}
}
