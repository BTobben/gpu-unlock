// Exercise the actual forward and inverse kernels on arbitrary bytes,
// independently of model scores. Compiled with the same sm_61 options.
#include "mmvq.cuh"
#include "quantize.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "stripe.cuh"
#include "stripe22.cuh"
#include "head20.cuh"
#include <vector>
#include <random>
#include <cstdio>
template<int K> static void check(){
    constexpr int groups=64;
    constexpr int size=groups*(K?4*K*18:64*210);
    std::vector<unsigned char> original(size),readback(size);
    std::mt19937 gen(61);
    for(auto &b:original)b=gen()&255;
    uint4 *p=nullptr;
    CUDA_CHECK(cudaMalloc(&p,size));
    CUDA_CHECK(cudaMemcpy(p,original.data(),size,cudaMemcpyHostToDevice));
    if constexpr(K)stripe14<K,false><<<groups,256>>>(p);
    else plane20<false,64><<<groups,256>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(readback.data(),p,size,cudaMemcpyDeviceToHost));
    if(readback==original)abort();
    if constexpr(K){
        std::vector<unsigned char> packed(size);
        CUDA_CHECK(cudaMemcpy(p,original.data(),size,cudaMemcpyHostToDevice));
        stripe22<K,false><<<groups,256>>>(p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(packed.data(),p,size,cudaMemcpyDeviceToHost));
        if(readback!=packed)abort();
    }
    if constexpr(K)stripe22<K,true><<<groups,256>>>(p);
    else plane20<true,64><<<groups,256>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(readback.data(),p,size,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(p));
    if(readback!=original)abort();
    printf("9B %s width=%d bytes=%d roundtrip=exact\n",K?"Q4_0":"Q6_K",K?K*32:4096,size);
}
int main(){
    check<128>();check<384>();check<0>();
}
