#pragma once
#include "head37.cuh"
namespace h43 {
// Preserve all 210 bytes. Store the two low words used by each lane
// consecutively. Pack 32 superblocks per group with 16-byte alignment.
static __global__ void store(const block_q6_K *w,uint2 *dst,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    const auto &q=w[i];
    auto p=(unsigned short*)dst+(i/32)*32*105;
    int b=i%32;
    #pragma unroll
    for(int j=0;j<64;j++)p[b*64+j]=((const unsigned short*)q.ql)[j];
    #pragma unroll
    for(int j=0;j<32;j++)p[32*64+b*32+j]=((const unsigned short*)q.qh)[j];
    #pragma unroll
    for(int j=0;j<8;j++)p[32*96+b*8+j]=((const unsigned short*)q.scales)[j];
    p[32*104+b]=__half_as_ushort(q.d);
}
inline void pack(const void *src,void *dst,int rows,cudaStream_t st){
    if(rows%32)abort();
    store<<<(10*rows+255)/256,256,0,st>>>((const block_q6_K*)src,(uint2*)dst,10*rows);
    CUDA_CHECK(cudaGetLastError());
}
// 0..63 plus 96 stays in one byte, toggling its top bit yields -32..31.
__device__ __forceinline__ int centered(unsigned q){
    return int((q+0x60606060u)^0x80808080u);
}
template<int C,int G,int U,bool Packed,int Parts>
__global__ void project(const block_q6_K *__restrict__ w,const block_q8_1 *__restrict__ x,float *out,int rows,int stride){
    static_assert(Parts==2 || Parts==4);
    int lane=threadIdx.x,l=lane&15,row=G*blockIdx.x+threadIdx.y;
    float sum[Parts][C]={};
    #pragma unroll U
    for(int t=0;t<10;t+=2*Parts){
        #pragma unroll
        for(int p=0;p<Parts;p++){
            int b=t+2*p+lane/16;
            if(b>=10)continue;
            int idx=10*row+b;
            int h=4*(l/8)+l%4,si=8*(l/8)+(l%8)/2;
            uint2 lo,hi;
            const int8_t *sc;
            float d;
            if constexpr(Packed){
                auto base=(const uint2*)w+840*(idx/32);
                int bi=idx%32;
                lo=__ldg(base+bi*16+l);
                hi=__ldg(base+512+bi*8+h);
                sc=(const int8_t*)(base+768+bi*2)+si;
                d=__half2float(__ldg((const half*)(base+832)+bi));
            }else{
                const auto &q=w[idx];
                lo=h37::read8<2>(q.ql,l,lane/16);
                hi=h37::read8<2>(q.qh,h,lane/16);
                sc=q.scales+si;
                d=__half2float(q.d);
            }
            hi.x>>=2*((l/4)%2);hi.y>>=2*((l/4)%2);
            float v[C]={};
            #pragma unroll
            for(int i=0;i<2;i++){
                int ix=centered(((lo.x>>(4*i))&0x0f0f0f0fu)|(((hi.x>>(4*i))<<4)&0x30303030u));
                int iy=centered(((lo.y>>(4*i))&0x0f0f0f0fu)|(((hi.y>>(4*i))<<4)&0x30303030u));
                int s=sc[4*i];
                #pragma unroll
                for(int c=0;c<C;c++){
                    const auto &a=x[c*stride+8*b+4*(l/8)+(l/4)%2+2*i];
                    int z=ggml_cuda_dp4a(ix,get_int_b4(a.qs,2*(l%4)),0);
                    z=ggml_cuda_dp4a(iy,get_int_b4(a.qs,2*(l%4)+1),z);
                    v[c]+=__low2float(a.ds)*(z*s);
                }
            }
            #pragma unroll
            for(int c=0;c<C;c++)sum[p][c]+=d*v[c];
        }
    }
    #pragma unroll
    for(int c=0;c<C;c++){
        float f=sum[0][c];
        #pragma unroll
        for(int p=1;p<Parts;p++)f+=sum[p][c];
        f=warp_reduce_sum<32,true>(f);
        if(!lane)out[c*rows+row]=f;
    }
}
template<int C,int G,int U,bool Packed,int Parts=2>
void run(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    project<C,G,U,Packed,Parts><<<rows/G,dim3(32,G),0,st>>>((const block_q6_K*)src,x,out,rows,80);
}
}
