#pragma once
#ifndef PASCAL_MMVQ_INCLUDED
#define PASCAL_MMVQ_INCLUDED
#include "mmvq.cuh"
#endif
#include "quantize.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include <type_traits>

// One 256-weight superblock. Planes consist of 16 pairs of low nibbles,
// four scale/min pairs, the unchanged half2, and (Q5 only) four high pairs.
// The extra four bytes per block avoid decoding 6-bit fields at every token.
namespace k35 {
template<bool Five> using Block = std::conditional_t<Five,block_q5_K,block_q4_K>;
template<bool Five> constexpr int stride = sizeof(Block<Five>)+4;
template<bool Five>
__global__ void reorder(const Block<Five> *__restrict__ src, unsigned char *__restrict__ dst,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int b=i/16, l=i%16;
    if(b>=count)return;
    const auto &w=src[b];
    const uint32_t *p=(const uint32_t*)w.qs+(l/4)*8+l%4;
    ((uint2*)dst)[i]=make_uint2(p[0],p[4]);
    if(l<4){
        uint32_t s=0;
        #pragma unroll
        for(int j=0;j<2;j++){
            const int pos=2*l+j, a=pos%4;
            int sc=pos<4 ? (w.scales[a]&63) : (w.scales[8+a]&15)|((w.scales[a]>>6)<<4);
            int mn=pos<4 ? (w.scales[4+a]&63) : (w.scales[8+a]>>4)|((w.scales[4+a]>>6)<<4);
            s|=sc<<(8*j);s|=mn<<(16+8*j);
        }
        ((uint32_t*)(dst+count*128))[4*b+l]=s;
        if constexpr(Five){
            auto h=(const uint32_t*)w.qh+l;
            ((uint2*)(dst+count*148))[4*b+l]=make_uint2(h[0],h[4]);
        }
    }
    if(!l)((half2*)(dst+count*144))[b]=w.dm;
}
template<bool Five> void pack(const void *src,void *dst,int count,cudaStream_t st){
    reorder<Five><<<(count+15)/16,256,0,st>>>((const Block<Five>*)src,(unsigned char*)dst,count);
    CUDA_CHECK(cudaGetLastError());
}
template<bool Five,bool Packed>
__device__ __forceinline__ float dot(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ a,
                                      int blocks,int b,int lane){
    if constexpr(!Packed){
        if constexpr(Five)return vec_dot_q5_K_q8_1(w,a,b,2*lane);
        else return vec_dot_q4_K_q8_1(w,a,b,2*lane);
    }
    const int pair=lane>>2,off=lane&3;
    uint2 lo=((const uint2*)w)[16*b+lane];
    unsigned sm=((const unsigned*)(w+128*blocks))[4*b+pair];
    half2 dm=((const half2*)(w+144*blocks))[b];
    int v[2]={int(lo.x),int(lo.y)},u[4];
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
        uint2 hi=((const uint2*)(w+148*blocks))[4*b+off];
        int h[2]={int(hi.x>>(pair*2)),int(hi.y>>(pair*2))};
        return vec_dot_q5_K_q8_1_impl_vmmq(v,h,u,sc,sc+2,dm,d);
    }else return vec_dot_q4_K_q8_1_impl_vmmq(v,u,sc,sc+2,dm,d);
}
// Preserve b13525's two independent per-lane accumulators for decode
// and four for the prompt tail. Only threads owning a sum are remapped.
template<bool Five,int K,int N,int W,int G,int R,bool Packed,int U>
__global__ void mv(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ a,float *out,int rows,int pitch){
    constexpr int Original=N==1?2:4,Parts=Original/W;
    static_assert(Original%W==0 && K%2==0);
    int l=threadIdx.x, warp=threadIdx.y%W, group=threadIdx.y/W;
    int row=(blockIdx.x*G+group)*R;
    float sum[Parts][R][N]={};
    #pragma unroll U
    for(int t=0;t<K;t+=2*Original){
        #pragma unroll
        for(int j=0;j<Parts;j++){
            int b=t+2*(warp*Parts+j)+(l>>4);
            if(b<K){
                #pragma unroll
                for(int r=0;r<R;r++){
                    #pragma unroll
                    for(int n=0;n<N;n++)
                        sum[j][r][n]+=dot<Five,Packed>(w,a+n*pitch+b*8,rows*K,(row+r)*K+b,l&15);
                }
            }
        }
    }
    // With W=1 all partials are registers. With W=Original the first
    // warp combines the other warps in original order.
    static_assert(W==1 || W==Original);
    __shared__ float buf[G][W>1?W-1:1][R][N][32];
    if constexpr(W>1){
        if(warp)for(int r=0;r<R;r++)for(int n=0;n<N;n++)buf[group][warp-1][r][n][l]=sum[0][r][n];
        __syncthreads();
        if(warp)return;
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int n=0;n<N;n++){
            float v=sum[0][r][n];
            #pragma unroll
            for(int j=1;j<Original;j++){
                if constexpr(W==1)v+=sum[j][r][n];
                else v+=buf[group][j-1][r][n][l];
            }
            v=warp_reduce_sum<32,true>(v);
            if(l==0)out[rows*n+row+r]=v;
        }
    }
}
template<bool Five,int K,int N,int W,int G,int R,bool Packed=true,int U=3>
void run(const void *w,const block_q8_1 *a,float *out,int rows,int pitch,cudaStream_t st){
    mv<Five,K,N,W,G,R,Packed,U><<<rows/(G*R),dim3(32,W*G),0,st>>>((const unsigned char*)w,a,out,rows,pitch);
}
}
