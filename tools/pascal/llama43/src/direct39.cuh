#pragma once
#include "direct38.cuh"
namespace d39 {
// Two neighboring blocks occupy exactly nine 32-bit words. Four lanes
// consume these blocks. The first scale is in word 0, the second in word 4.
template<int M>
__device__ __forceinline__ uint2 read39(const block_q4_0 &w,int lane,float &scale){
    const int i=lane&3, odd=i>>1;
    const unsigned *a=(const unsigned*)(&w-odd);
    if constexpr(M<4){
        scale=__half2float(w.d);
        return d38::read<M>(w,lane&1);
    }
    const unsigned *p=a+2*i+odd;
    unsigned x=__ldg(p),y=__ldg(p+1);
    unsigned z;
    if constexpr(M==4 || M==5){
        z=__ldg(p+2-odd);
        // All lanes execute the same shuffle, even on the short last tile.
        unsigned h=__shfl_sync(0xffffffffu,(i&1)?z:x,odd,4);
        scale=__half2float(__ushort_as_half((unsigned short)(h>>(16*odd))));
    }else if constexpr(M==6 || M==7){
        unsigned h=__ldg(a+4*odd);
        unsigned next=__shfl_xor_sync(0xffffffffu,x,1);
        z=(i&1)?__ldg(a+4):next;
        scale=__half2float(__ushort_as_half((unsigned short)(h>>(16*odd))));
    }else{
        // All four lanes share the middle word. Lane zero supplies scale 0.
        const unsigned mid=__ldg(a+4);
        const unsigned first=__shfl_sync(0xffffffffu,x,0,4);
        unsigned next=__shfl_xor_sync(0xffffffffu,x,1);
        z=(i&1)?mid:next;
        scale=__half2float(__ushort_as_half((unsigned short)(odd?mid>>16:first)));
    }
    if constexpr(M%2){
        const unsigned perm=odd?0x3210:0x5432;
        return make_uint2(__byte_perm(x,y,perm),__byte_perm(y,z,perm));
    }
    return make_uint2(__funnelshift_r(x,y,16*(1-odd)),__funnelshift_r(y,z,16*(1-odd)));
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
                float scale;auto v=read39<M>(w,lane,scale);
                int pair[]={int(v.x),int(v.y)};
                sum[p][r]+=vec_dot_q4_0_q8_1_impl<2>(pair,z,scale,q.ds);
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
