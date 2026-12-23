#include "merge32.cuh"
static thread_local bool special42=false;
static __global__ void reduce42(const float *parts,const float2 *meta,float *out){
    constexpr int n=15;
    __shared__ float2 weights[32];
    int d=threadIdx.x, head=blockIdx.x;
    if(d<32){
        float2 a=d<n?meta[head*n+d]:make_float2(-FLT_MAX,0);
        float m=warp_reduce_max<32>(a.x);
        weights[d]=make_float2(expf(a.x-m),a.y);
    }
    __syncthreads();
    float num=0,den=0;
    #pragma unroll
    for(int i=0;i<n;++i){
        float2 w=weights[i];
        num+=w.x*parts[(head*n+i)*256+d];
        den+=w.x*w.y;
    }
    out[head*256+d]=fattn_normalize(num,den);
}
