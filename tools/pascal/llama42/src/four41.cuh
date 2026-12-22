#pragma once
#include "direct39.cuh"
namespace t41 {
// b13525, Q4_0 x four Q8_1 columns. Retain the four Pascal partial
// sums and their exact addition order while sharing the two weight words.
template<int K,int M,int W,int G,int R>
__global__ void four(const block_q4_0 *__restrict__ wt,const block_q8_1 *__restrict__ x,float *out,int rows,int stride){
    static_assert(K%16==0 && (W==1 || W==2 || W==4));
    int lane=threadIdx.x,group=threadIdx.y/W,warp=threadIdx.y%W;
    int row=R*(blockIdx.x*G+group),i=2*(lane%2);
    float sum[4/W][4][R]={};
    #pragma unroll
    for(int j=0;j<K;j+=64){
        #pragma unroll
        for(int p=0;p<4/W;p++){
            int b=j+(warp*(4/W)+p)*16+lane/2;
            if(b>=K)continue;
            float scales[R];
            uint2 pair[R];
            #pragma unroll
            for(int r=0;r<R;r++)pair[r]=d39::read39<M>(wt[(row+r)*K+b],lane,scales[r]);
            #pragma unroll
            for(int c=0;c<4;c++){
                const auto &q=x[c*stride+b];
                int z[]={get_int_b4(q.qs,i),get_int_b4(q.qs,i+4),get_int_b4(q.qs,i+1),get_int_b4(q.qs,i+5)};
                #pragma unroll
                for(int r=0;r<R;r++){
                    int v[]={int(pair[r].x),int(pair[r].y)};
                    sum[p][c][r]+=vec_dot_q4_0_q8_1_impl<2>(v,z,scales[r],q.ds);
                }
            }
        }
    }
    __shared__ float buf[G][3][4][R][32];
    if constexpr(W>1){
        if(warp)for(int p=0;p<4/W;p++)for(int c=0;c<4;c++)for(int r=0;r<R;r++)
            buf[group][warp*(4/W)+p-1][c][r][lane]=sum[p][c][r];
        __syncthreads();
        if(warp)return;
    }
    #pragma unroll
    for(int c=0;c<4;c++)for(int r=0;r<R;r++){
        float total=sum[0][c][r];
        for(int p=1;p<4/W;p++)total+=sum[p][c][r];
        for(int p=4/W;p<4;p++)total+=buf[group][p-1][c][r][lane];
        float f=warp_reduce_sum<32,true>(total);
        if(!lane)out[c*rows+row+r]=f;
    }
}
template<int K,int M,int W,int G,int R>
void run(const void *src,const block_q8_1 *x,float *out,int rows,cudaStream_t st){
    constexpr int stride=GGML_PAD(K*32,MATRIX_ROW_PADDING)/32;
    four<K,M,W,G,R><<<rows/(G*R),dim3(32,W*G),0,st>>>((const block_q4_0*)src,x,out,rows,stride);
}
}
