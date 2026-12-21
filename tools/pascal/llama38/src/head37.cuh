#pragma once
#include "mmvq.cuh"
#include "quantize.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "head20.cuh"

namespace h37 {
// A Q6_K block is 210 bytes. Even and odd superblocks start on a
// four-byte boundary and two bytes past it, respectively. All selected
// widths have an even number of blocks. Every lane fetches 8 data bytes.
static_assert(sizeof(block_q6_K)==210 && offsetof(block_q6_K,qh)==128);
template<int Mode>
__device__ __forceinline__ uint2 read8(const uint8_t *p,int off,int odd){
    if constexpr(Mode==0)
        return make_uint2(get_int_b2(p,off*2),get_int_b2(p,off*2+1));
    if constexpr(Mode==1){
        // Aligned 32-bit words. The previous half-word only occurs in an
        // odd block. The third read ends inside the next plane of this block.
        auto a=(const unsigned *)(p-2*odd)+2*off;
        unsigned x=__ldg(a),y=__ldg(a+1),z=__ldg(a+2);
        return make_uint2(__funnelshift_r(x,y,16*odd),__funnelshift_r(y,z,16*odd));
    }
    // Align down to an eight-byte boundary. The last read of qh fits
    // inside the 16-byte scale array. No tail padding is required.
    auto addr=(uintptr_t)(p+8*off);
    auto a=(const uint2 *)(addr & ~uintptr_t(7));
    uint2 x=__ldg(a),y=__ldg(a+1);
    unsigned shift=8*(addr&7);
    if(shift>=32){x=make_uint2(x.y,y.x);y.x=y.y;}
    return make_uint2(__funnelshift_r(x.x,x.y,shift),__funnelshift_r(x.y,y.x,shift));
}
// Two independent partial sums per lane. Preserve the release kernel's
// DP4A products, FP32 evaluation order, and XOR warp reduction.
template<int K,int Mode,int G,int W,int Unroll>
__global__ void head(const block_q6_K *__restrict__ w,const block_q8_1 *__restrict__ x,float *out){
    static_assert(K%2==0 && (W==1 || W==2));
    int lane=threadIdx.x,l=lane%16,group=threadIdx.y/W,warp=threadIdx.y%W;
    int row=G*blockIdx.x+group;
    float sum[2/W]={};
    #pragma unroll Unroll
    for(int t=0;t<K;t+=4){
        #pragma unroll
        for(int p=0;p<2/W;p++){
            int b=t+2*(warp+p)+lane/16;
            if(b>=K)continue;
            const auto &q=w[row*K+b];
            uint2 lo=read8<Mode>(q.ql,l,lane/16);
            uint2 hi=read8<Mode>(q.qh,4*(l/8)+l%4,lane/16);
            int shift=2*((l/4)%2);
            hi.x>>=shift;hi.y>>=shift;
            auto sc=q.scales+8*(l/8)+(l%8)/2;
            auto a=x+8*b+4*(l/8)+(l/4)%2;
            float v=0;
            #pragma unroll
            for(int i=0;i<2;i++){
                unsigned u=lo.x>>(4*i),r=lo.y>>(4*i);
                int ix=signed6((u&0x0f0f0f0fu)|(((hi.x>>(4*i))<<4)&0x30303030u));
                int iy=signed6((r&0x0f0f0f0fu)|(((hi.y>>(4*i))<<4)&0x30303030u));
                int z=ggml_cuda_dp4a(ix,get_int_b4(a[2*i].qs,2*(l%4)),0);
                z=ggml_cuda_dp4a(iy,get_int_b4(a[2*i].qs,2*(l%4)+1),z);
                v+=__low2float(a[2*i].ds)*(z*int(sc[4*i]));
            }
            sum[p]+=__half2float(q.d)*v;
        }
    }
    __shared__ float buf[G][32];
    float both;
    if constexpr(W==2){
        if(warp)buf[group][lane]=sum[0];
        __syncthreads();
        if(warp)return;
        both=sum[0]+buf[group][lane];
    }else both=sum[0]+sum[1];
    float f=warp_reduce_sum<32,true>(both);
    if(!lane)out[row]=f;
}
template<int K,int Mode,int G,int W,int U>
void run(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    head<K,Mode,G,W,U><<<rows/G,dim3(32,W*G),0,st>>>((const block_q6_K*)src,x,out);
}
}
