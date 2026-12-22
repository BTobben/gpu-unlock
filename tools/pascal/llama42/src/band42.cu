#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if((x)!=cudaSuccess)abort(); } while(0)
// Streaming reads, one checksum per thread. The result buffer is tiny compared with the input.
__global__ void scan42(const uint4 *src,unsigned *out,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    uint4 v={0,0,0,0};
    #pragma unroll 8
    for(int j=i;j<n;j+=blockDim.x*gridDim.x){
        uint4 x=__ldg(src+j);
        v.x^=x.x;v.y^=x.y;v.z^=x.z;v.w^=x.w;
    }
    out[i]=v.x^v.y^v.z^v.w;
}
int main(){
    constexpr int bytes=256<<20;
    uint4 *a,*b;
    CHECK(cudaMalloc(&a,bytes));CHECK(cudaMalloc(&b,bytes));CHECK(cudaMemset(a,0x71,bytes));
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
    puts("kind,round,bytes,ms,GBs");
    for(int r=-3;r<31;r++)for(int k=0;k<2;k++){
        CHECK(cudaEventRecord(start));
        for(int i=0;i<8;i++){
            if(k)CHECK(cudaMemcpyAsync(b,a,bytes,cudaMemcpyDeviceToDevice));
            else scan42<<<240,256>>>(a,(unsigned*)b,bytes/16);
        }
        CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
        float ms;CHECK(cudaEventElapsedTime(&ms,start,end));
        if(r>=0)printf("%s,%d,%d,%.6f,%.6f\n",k?"copy":"read",r,bytes*(1+k),ms/8,bytes*(1+k)*8.0/ms/1.e6);
    }
    CHECK(cudaFree(a));CHECK(cudaFree(b));
    CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));
}
