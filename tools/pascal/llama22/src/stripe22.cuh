#pragma once
// Transform private groups of four 9B rows. Write consecutive packed
// words rather than scattering 16-bit stores across global memory.
// In the reverse direction regroup the scattered words in shared memory
// before emitting complete 16-byte transactions in the original order.
template<int K,bool Back> __global__ void stripe22(uint4 *data){
    static_assert(K==128 || K==384);
    constexpr int words=36*K/8;
    __shared__ uint4 buf[words];
    auto p=data+blockIdx.x*words;
    auto sm=(unsigned short*)buf;
    auto global=(unsigned short*)p;
    const auto src=Back?global:sm;
    auto dst=Back?sm:global;
    if constexpr(!Back){
        for(int i=threadIdx.x;i<words;i+=256)buf[i]=p[i];
        __syncthreads();
    }
    // One thread per 32 weights, including its half scale. Adjacent
    // threads own the four consecutive rows within one scale group.
    for(int i=threadIdx.x;i<4*K;i+=256){
        int b=i/4,r=i%4;
        int off=(r*K+b)*9;
        int at=(r/2)*16*K+16*b+4*(r%2);
        if constexpr(Back){
            dst[off]=src[32*K+i];
            #pragma unroll
            for(int j=0;j<2;j++){
                ushort4 v=((const ushort4*)src)[at/4+2*j];
                dst[off+1+4*j]=v.x;dst[off+2+4*j]=v.y;
                dst[off+3+4*j]=v.z;dst[off+4+4*j]=v.w;
            }
        }else{
            dst[32*K+i]=src[off];
            #pragma unroll
            for(int j=0;j<2;j++){
                int k=off+1+4*j;
                ((ushort4*)dst)[at/4+2*j]=make_ushort4(src[k],src[k+1],src[k+2],src[k+3]);
            }
        }
    }
    if constexpr(Back){
        __syncthreads();
        for(int i=threadIdx.x;i<words;i+=256)p[i]=buf[i];
    }
}
