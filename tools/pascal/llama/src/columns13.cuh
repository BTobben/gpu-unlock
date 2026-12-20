#pragma once
// K and V projections have just 512 output rows. The previous dispatch
// launched one flat kernel per input. Keep all columns of the verifier
// in the same warp, decoding the packed nibble pair only once. The two
// accumulators have exactly the phase-12 block order.
template<int N,int C,int U>
__global__ void columns13(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ x,
                          int pitch,float *__restrict__ y){
    constexpr int NB=112;
    const int lane=threadIdx.x,row=blockIdx.x*C+threadIdx.y,l=2*(lane&1);
    float sum[2][N]={};
    #pragma unroll U
    for(int j=0;j<NB;j+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            const int b=j+p*16+lane/2;
            if(b>=NB)continue;
            int idx=row*NB+b;
            const auto *tile=w+576*(idx/32);
            const int i=idx%32;
            int2 v=__ldg((const int2*)tile+2*i+(lane&1));
            const float scale=__half2float(((const half*)(tile+512))[i]);
            int a[]={v.x,v.y};
            #pragma unroll
            for(int t=0;t<N;t++){
                const auto &q=x[t*pitch+b];
                int z[]={get_int_b4(q.qs,l),get_int_b4(q.qs,l+4),get_int_b4(q.qs,l+1),get_int_b4(q.qs,l+5)};
                sum[p][t]+=vec_dot_q4_0_q8_1_impl<2>(a,z,scale,q.ds);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float f=warp_reduce_sum<32,true>(sum[0][t]+sum[1][t]);
        if(!lane)y[t*512+row]=f;
    }
}
inline void project13(int n,const void *w,const void *x,int pitch,float *y,cudaStream_t stream){
#define COL13(N) case N:columns13<N,2,4><<<256,dim3(32,2),0,stream>>>((const unsigned char*)w,(const block_q8_1*)x,pitch,y);break
    switch(n){COL13(2);COL13(3);COL13(4);default:abort();}
#undef COL13
}
