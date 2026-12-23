#pragma once
#ifndef PASCAL_MMVQ_INCLUDED
#define PASCAL_MMVQ_INCLUDED
#include "mmvq.cuh"
#endif
#include "quantize.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"

namespace d38 {
static_assert(sizeof(block_q4_0)==18 && offsetof(block_q4_0,qs)==2);
template<int Mode> __device__ __forceinline__ uint2 read(const block_q4_0 &w,int halfblock){
    if constexpr(Mode==0)
        return make_uint2(get_int_b2(w.qs,2*halfblock),get_int_b2(w.qs,2*halfblock+1));
    uintptr_t p=(uintptr_t)(w.qs+8*halfblock);
    if constexpr(Mode==1){
        // Three naturally aligned words span a misaligned 8-byte payload.
        auto a=(const unsigned *)(p&~uintptr_t(3));
        unsigned s=8*(p&2),x=__ldg(a),y=__ldg(a+1),z=__ldg(a+1+int(s!=0));
        return make_uint2(__funnelshift_r(x,y,s),__funnelshift_r(y,z,s));
    }
    // Both aligned loads contain part of this payload. No right-hand
    // padding is required, even for the final half of the very last row.
    auto a=(const uint2 *)(p&~uintptr_t(7));
    auto b=(const uint2 *)((p+7)&~uintptr_t(7));
    uint2 x,y;
    if constexpr(Mode==2){x=__ldg(a);y=__ldg(b);}
    else {x=__ldcg(a);y=__ldcg(b);}
    unsigned shift=8*(p&7);
    if(shift>=32){x=make_uint2(x.y,y.x);y.x=y.y;}
    return make_uint2(__funnelshift_r(x.x,x.y,shift),__funnelshift_r(x.y,y.x,shift));
}
// Keep the two independent FP32 sums of the b13525 sm_61 implementation.
// Share each activation across consecutive output rows without repacking.
template<int K,int M,int R,int W,int G,int U>
__global__ void direct(const block_q4_0 *__restrict__ wt,const block_q8_1 *__restrict__ x,float *out){
    static_assert(K%16==0 && (W==1 || W==2));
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
                auto v=read<M>(w,l);
                int pair[]={int(v.x),int(v.y)};
                sum[p][r]+=vec_dot_q4_0_q8_1_impl<2>(pair,z,__half2float(w.d),q.ds);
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
template<int K,int M,int R,int W,int G,int U>
void run(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    direct<K,M,R,W,G,U><<<rows/(G*R),dim3(32,W*G),0,st>>>((const block_q4_0*)src,x,out);
}
}
