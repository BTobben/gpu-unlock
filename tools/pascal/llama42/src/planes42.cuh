#pragma once
#include "dispatch39.cuh"
namespace p42 {
// Pure transpose of bytes. No re-quantization, no scale conversion at pack time.
static __global__ void pack(const block_q4_0 *w,uint2 *dst,int count) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=count)return;
    reinterpret_cast<half*>(dst+2*count)[b]=w[b].d;
    #pragma unroll
    for(int j=0;j<2;j++) dst[2*b+j]=d38::read<0>(w[b],j);
}
// C=2 is a pair of independent columns, not two consecutive autoregressive steps.
template<int K,int C,int R,int G,int U>
__global__ void mv(const uint2 *__restrict__ wt,const block_q8_1 *__restrict__ x,float *out,int rows,int stride){
    int lane=threadIdx.x,row=R*(blockIdx.x*G+threadIdx.y);
    const half *scale=reinterpret_cast<const half*>(wt+2*K*rows);
    float sum[2][R][C]={};
    #pragma unroll U
    for(int j=0;j<K;j+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            int b=j+p*16+lane/2;
            if(b>=K)continue;
            int z[C][4];half2 ds[C];
            #pragma unroll
            for(int c=0;c<C;c++){
                const auto &q=x[b+c*stride];
                int i=2*(lane&1);
                z[c][0]=get_int_b4(q.qs,i);z[c][1]=get_int_b4(q.qs,i+4);
                z[c][2]=get_int_b4(q.qs,i+1);z[c][3]=get_int_b4(q.qs,i+5);
                ds[c]=q.ds;
            }
            #pragma unroll
            for(int r=0;r<R;r++){
                int pos=(row+r)*K+b;
                uint2 v=__ldg(wt+2*pos+(lane&1));
                float d=__half2float(__ldg(scale+pos));
                int pair[]={int(v.x),int(v.y)};
                #pragma unroll
                for(int c=0;c<C;c++)
                    sum[p][r][c]+=vec_dot_q4_0_q8_1_impl<2>(pair,z[c],d,ds[c]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int c=0;c<C;c++){
            float y=warp_reduce_sum<32,true>(sum[0][r][c]+sum[1][r][c]);
            if(!lane)out[c*rows+row+r]=y;
        }
    }
}
template<int K,int C,int R,int G,int U>
void run(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    mv<K,C,R,G,U><<<rows/(G*R),dim3(32,G),0,st>>>((const uint2*)src,x,out,rows,K);
}
}
