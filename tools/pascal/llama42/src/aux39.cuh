#pragma once
#include "k35.cuh"
namespace aux39 {
template<int W,int G,int R,int U>
void five(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    k35::run<true,16,1,W,G,R,false,U>(src,x,out,rows,128,st);
}
// Read both aligned 32-bit words and the original scale/min pair in place.
template<int W,int G,int R,int U>
__global__ void direct(const block_q4_1 *__restrict__ wt,const block_q8_1 *__restrict__ x,float *out){
    constexpr int K=288;
    int lane=threadIdx.x,group=threadIdx.y/W,warp=threadIdx.y%W;
    int row=R*(blockIdx.x*G+group),l=lane%2;
    float sum[2/W][R]={};
    #pragma unroll U
    for(int j=0;j<K;j+=32){
        #pragma unroll
        for(int p=0;p<2/W;p++){
            int b=j+(warp+p)*16+lane/2;
            if(b>=K)continue;
            const auto &q=x[b];
            int i=2*l;
            int z[]={get_int_b4(q.qs,i),get_int_b4(q.qs,i+4),get_int_b4(q.qs,i+1),get_int_b4(q.qs,i+5)};
            #pragma unroll
            for(int r=0;r<R;r++){
                auto &w=wt[(row+r)*K+b];
                int pair[]={get_int_b4(w.qs,i),get_int_b4(w.qs,i+1)};
                sum[p][r]+=vec_dot_q4_1_q8_1_impl<2>(pair,z,w.dm,q.ds);
            }
        }
    }
    __shared__ float buf[G][R][32];
    if constexpr(W==2){
        if(warp)for(int r=0;r<R;r++)buf[group][r][lane]=sum[0][r];
        __syncthreads();
        if(warp)return;
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        float total=sum[0][r];
        if constexpr(W==2)total+=buf[group][r][lane];
        else total+=sum[1][r];
        float f=warp_reduce_sum<32,true>(total);
        if(!lane)out[row+r]=f;
    }
}
template<int W,int G,int R,int U>
void four(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    direct<W,G,R,U><<<rows/(G*R),dim3(32,W*G),0,st>>>((const block_q4_1*)src,x,out);
}
}
