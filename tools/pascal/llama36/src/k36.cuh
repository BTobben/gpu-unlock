#pragma once
#include "k35.cuh"

// A compact read-only side table. Leave the low bits and the Q5 high
// plane at their original GGUF addresses. Four entries per superblock.
namespace k36 {
using k35::Block;
template<bool Five,bool DM>
__global__ void metadata(const Block<Five> *w,unsigned *dst,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int b=i/4,pair=i%4;
    if(b>=count)return;
    const auto &v=w[b];
    unsigned s=0;
    #pragma unroll
    for(int j=0;j<2;j++){
        const int pos=2*pair+j,a=pos%4;
        unsigned sc=pos<4 ? (v.scales[a]&63) : (v.scales[8+a]&15)|((v.scales[a]>>6)<<4);
        unsigned mn=pos<4 ? (v.scales[4+a]&63) : (v.scales[8+a]>>4)|((v.scales[4+a]>>6)<<4);
        s|=sc<<(8*j);s|=mn<<(16+8*j);
    }
    dst[i]=s;
    if constexpr(DM)if(!pair)((half2*)(dst+count*4))[b]=v.dm;
}
template<bool Five,bool DM> void pack(const void *src,void *dst,int count,cudaStream_t st){
    metadata<Five,DM><<<(count+63)/64,256,0,st>>>((const Block<Five>*)src,(unsigned*)dst,count);
    CUDA_CHECK(cudaGetLastError());
}
template<bool Five,bool DM>
__device__ __forceinline__ float dot(const Block<Five> *__restrict__ w,const unsigned *__restrict__ meta,
                                      const block_q8_1 *__restrict__ a,int blocks,int b,int lane){
    const int pair=lane>>2,off=lane&3;
    const int *lo=(const int*)w[b].qs+8*pair+off;
    unsigned sm=meta[4*b+pair];
    half2 dm;
    if constexpr(DM)dm=((const half2*)(meta+4*blocks))[b];
    else dm=w[b].dm;
    int v[2]={lo[0],lo[4]},u[4];
    float d[2];
    #pragma unroll
    for(int j=0;j<2;j++){
        auto &q=a[2*pair+j];
        d[j]=__low2float(q.ds);
        const int *p=(const int*)q.qs+off;
        u[2*j]=p[0];u[2*j+1]=p[4];
    }
    const auto sc=(const uint8_t*)&sm;
    if constexpr(Five){
        const unsigned *hi=(const unsigned*)w[b].qh+off;
        int h[2]={int(hi[0]>>(pair*2)),int(hi[4]>>(pair*2))};
        return vec_dot_q5_K_q8_1_impl_vmmq(v,h,u,sc,sc+2,dm,d);
    }else return vec_dot_q4_K_q8_1_impl_vmmq(v,u,sc,sc+2,dm,d);
}
// Preserve the exact lane, warp and block sums of b13525 on Pascal.
template<bool Five,int K,int W,int G,int R,int U,bool DM>
__global__ void mv(const Block<Five> *__restrict__ w,const unsigned *__restrict__ meta,
                   const block_q8_1 *__restrict__ a,float *out,int rows){
    static_assert((W==1 || W==2) && K%2==0);
    int l=threadIdx.x,warp=threadIdx.y%W,group=threadIdx.y/W;
    int row=(blockIdx.x*G+group)*R;
    float sum[2/W][R]={};
    #pragma unroll U
    for(int t=0;t<K;t+=4){
        #pragma unroll
        for(int j=0;j<2/W;j++){
            int b=t+2*(warp+j)+(l>>4);
            if(b<K){
                #pragma unroll
                for(int r=0;r<R;r++)sum[j][r]+=dot<Five,DM>(w,meta,a+b*8,rows*K,(row+r)*K+b,l&15);
            }
        }
    }
    __shared__ float buf[G][R][32];
    if constexpr(W==2){
        if(warp)for(int r=0;r<R;r++)buf[group][r][l]=sum[0][r];
        __syncthreads();
        if(warp)return;
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        float v=sum[0][r];
        if constexpr(W==1)v+=sum[1][r];
        else v+=buf[group][r][l];
        v=warp_reduce_sum<32,true>(v);
        if(!l)out[row+r]=v;
    }
}
template<bool Five,int K,int W,int G,int R,int U,bool DM>
void run(const void *w,const void *meta,const block_q8_1 *a,float *out,int rows,cudaStream_t st){
    mv<Five,K,W,G,R,U,DM><<<rows/(G*R),dim3(32,W*G),0,st>>>((const Block<Five>*)w,(const unsigned*)meta,a,out,rows);
}
}
