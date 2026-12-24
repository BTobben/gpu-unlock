static thread_local fattn_kernel_t grid38=nullptr;
static thread_local int merge38=0;
static thread_local int last38=0;
// One reference split per lane. Share scales across all eight warps and
// retain ascending split order in both FP32 accumulation chains.
template<int D,int N> static __global__ void reduce38(const float *parts,const float2 *meta,float *out,int n){
    __shared__ float2 weights[32];
    int d=threadIdx.x, head=blockIdx.x;
    if(d<32){
        float2 a=d<n?meta[head*n+d]:make_float2(-FLT_MAX,0);
        float m=warp_reduce_max<32>(a.x);
        weights[d]=make_float2(expf(a.x-m),a.y);
    }
    __syncthreads();
    float num=0,den=0;
    #pragma unroll 8
    for(int i=0;i<(N?N:n);++i){
        float2 w=weights[i];
        num+=w.x*parts[(head*n+i)*D+d];
        den+=w.x*w.y;
    }
    out[head*D+d]=fattn_normalize(num,den);
}
