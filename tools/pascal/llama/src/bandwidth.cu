// Device-only streaming read and copy controls, no weights or inference.
// One output per thread prevents the read-only load sequence from disappearing.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#define CHECK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)
constexpr int N=1<<24, M=1<<17;
constexpr size_t bytes=N*sizeof(uint4);
__global__ void sweep(const uint4 *__restrict__ a,uint4 *__restrict__ b){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    uint4 s=make_uint4(0,0,0,0);
    #pragma unroll 8
    for(int j=i;j<N;j+=M){
        uint4 v=a[j];
        s.x^=v.x;s.y^=v.y;s.z^=v.z;s.w^=v.w;
    }
    b[i]=s;
}
int main(){
    std::vector<uint4> a(N),res(M);
    std::mt19937 rng(61);
    for(auto &i:a)i=make_uint4(rng(),rng(),rng(),rng());
    uint4 *x,*y;CHECK(cudaMalloc(&x,bytes));CHECK(cudaMalloc(&y,bytes));
    CHECK(cudaMemcpy(x,a.data(),bytes,cudaMemcpyHostToDevice));
    cudaEvent_t t0,t1;CHECK(cudaEventCreate(&t0));CHECK(cudaEventCreate(&t1));
    printf("round,operation,bytes_per_sweep,repeats,ms,GBs\n");
    for(int r=-1;r<9;r++) for(int q=0;q<2;q++){
        bool copy=(q+r+2)%2;
        constexpr int rounds=16;
        CHECK(cudaEventRecord(t0));
        for(int i=0;i<rounds;i++){
            if(copy)CHECK(cudaMemcpyAsync(y,x,bytes,cudaMemcpyDeviceToDevice));
            else sweep<<<M/256,256>>>(x,y);
        }
        CHECK(cudaEventRecord(t1));CHECK(cudaEventSynchronize(t1));float ms;
        CHECK(cudaEventElapsedTime(&ms,t0,t1));
        if(r>=0)printf("%d,%s,%zu,%d,%.5f,%.5f\n",r,copy?"copy":"read",bytes*(copy?2:1),rounds,
            ms,bytes*(copy?2.:1.)*rounds/1e6/ms);
        CHECK(cudaMemcpy(res.data(),y,M*sizeof(uint4),cudaMemcpyDeviceToHost));
        for(int i=0;i<M;i+=127){
            uint4 z=a[i];
            if(!copy)for(int j=i+M;j<N;j+=M){
                z.x^=a[j].x;z.y^=a[j].y;z.z^=a[j].z;z.w^=a[j].w;
            }
            if(z.x!=res[i].x||z.y!=res[i].y||z.z!=res[i].z||z.w!=res[i].w)return 3;
        }
    }
    CHECK(cudaFree(x));CHECK(cudaFree(y));CHECK(cudaEventDestroy(t0));CHECK(cudaEventDestroy(t1));
}
