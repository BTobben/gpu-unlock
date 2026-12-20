// Compare launch configurations of exactly the same two-warp reduction.
// Deterministic nonzero bytes keep half scales finite. Full server audits
// with actual model weights are required separately.
#include "mmvq.cuh"
#include "quantize.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "stripe.cuh"
#include "head20.cuh"
#include <vector>
#include <functional>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstring>
__global__ void init22(unsigned *p,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n){
        unsigned x=i+61u;
        x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
        p[i]=(x&0x3f3f3f3fu)|0x01010101u;
    }
}
static unsigned char *w;
static block_q8_1 *x;
static float *out;
struct Test{int g,u,stream;std::function<void()> launch;};
template<int K,int Rows,bool Head=false> void sweep(){
    constexpr int bytes=Head?K*210*Rows:K*18*Rows;
    constexpr int reps=bytes>200000000?2:16;
    std::vector<Test> tests;
    if constexpr(Head){
#define HEAD(G,U) tests.push_back({G,U,0,[](){head20<1,G,U,true,true,K><<<Rows/G,dim3(32,2*G)>>>((block_q6_K*)w,x,K*8,out);}})
        HEAD(2,2);HEAD(1,2);HEAD(4,2);HEAD(2,4);HEAD(4,4);HEAD(1,4);HEAD(8,2);
#undef HEAD
    }else{
#define MAT(G,U,S) tests.push_back({G,U,S,[](){mat14<K,1,G,U,S><<<Rows/(4*G),dim3(32,2*G)>>>(w,x,K,out,Rows);}})
        if constexpr(K>=192){MAT(1,2,1);MAT(2,2,1);}else{MAT(2,2,1);MAT(1,2,1);}
        MAT(4,2,1);MAT(1,4,1);MAT(2,4,1);MAT(4,4,1);
        MAT(1,2,0);MAT(2,2,0);MAT(4,2,0);MAT(2,4,0);
#undef MAT
    }
    std::vector<float> a(Rows),b(Rows);
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    bool first=true;
    for(auto &t:tests){
        CUDA_CHECK(cudaMemset(out,0xff,Rows*4));
        t.launch();
        CUDA_CHECK(cudaMemcpy(b.data(),out,Rows*4,cudaMemcpyDeviceToHost));
        for(auto f:b)if(!std::isfinite(f))abort();
        if(first){a=b;first=false;}
        if(memcmp(a.data(),b.data(),Rows*4))abort();
    }
    std::mt19937 rng(61);
    for(int round=0;round<7;round++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto &t:tests){
            CUDA_CHECK(cudaEventRecord(start));
            for(int j=0;j<reps;j++)t.launch();
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%s,%d,%d,%d,%d,%d,%d,%.5f,%.4f\n",Head?"Q6_K":"Q4_0",K,Rows,t.g,t.u,t.stream,round,1000*ms/reps,bytes*double(reps)/ms/1e6);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    fflush(stdout);
}
int main(){
    constexpr int bytes=16*210*248320;
    CUDA_CHECK(cudaMalloc(&w,bytes));CUDA_CHECK(cudaMalloc(&x,384*sizeof(block_q8_1)));CUDA_CHECK(cudaMalloc(&out,248320*4));
    init22<<<bytes/1024,256>>>((unsigned*)w,bytes/4);
    init22<<<16,256>>>((unsigned*)x,384*sizeof(block_q8_1)/4);
    puts("type,blocks,rows,groups,unroll,stream,round,us,GBs");
    sweep<80,9216>();sweep<288,2560>();sweep<128,12288>();sweep<384,4096>();
    sweep<10,248320,true>();sweep<16,248320,true>();
    CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(out));
}
