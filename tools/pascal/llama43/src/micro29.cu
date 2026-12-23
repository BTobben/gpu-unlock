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
#include "launch22.cuh"
#include "kernels29.cuh"
static unsigned char *raw,*alt;
struct Test{const char *name;std::function<void()> launch;};
template<int K,int Rows,int N=1> void sweep(){
    constexpr bool head=K==10;
    constexpr int bytes=head?K*210*Rows:K*18*Rows;
#ifdef HEAD29
    constexpr int reps=17,rounds=41;
#else
    constexpr int reps=head?2:16,rounds=9;
#endif
    constexpr int size=Rows*N*sizeof(float);
    std::vector<Test> tests;
#ifdef NATIVE29
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=head?K*256:K*32;
    weight.type=head?GGML_TYPE_Q6_K:GGML_TYPE_Q4_0;
    output.ne[0]=Rows;
    tests.push_back({"native",[&](){
        ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,(const char*)raw,nullptr,
            (const char*)x,out,0,Rows,N,input.ne[0],0);
    }});
#endif
    CUDA_CHECK(cudaMemcpy(w,raw,bytes,cudaMemcpyDeviceToDevice));
    if constexpr(head){
        plane_layout(w,Rows,false,0);
        store29<<<(bytes/2+255)/256,256>>>((unsigned short*)raw,(unsigned short*)alt);
        tests.push_back({"p28",[](){launch_head22<K>(w,x,80,out,Rows,0);}});
#define HEAD(G) tests.push_back({"aligned"#G,[](){head29<1,G,2,true,true,K><<<Rows/G,dim3(32,2*G)>>>((block_q6_K*)alt,x,80,out);}})
        HEAD(1);
#ifndef HEAD29
        HEAD(2);HEAD(4);
#endif
#undef HEAD
    }else{
        stripe14<K,false><<<Rows/4,256>>>((uint4*)w);
        stripe29<K,false><<<Rows/4,256>>>((const uint4*)raw,(uint4*)alt);
        std::vector<unsigned char> u(bytes),v(bytes);
        CUDA_CHECK(cudaMemcpy(u.data(),w,bytes,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v.data(),alt,bytes,cudaMemcpyDeviceToHost));
        if(u!=v)abort();
        if constexpr(N==1){
            tests.push_back({"p28",[](){launch_mat22<K>(w,x,K,out,Rows,0);}});
#define MAT(G) tests.push_back({"single"#G,[](){single29<K,1,G,2,true><<<Rows/(4*G),dim3(32,G)>>>(w,x,K,out,Rows);}})
            MAT(1);MAT(2);MAT(4);MAT(8);
#undef MAT
        }else{
#define FOUR(G,U) tests.push_back({"four"#G"u"#U,[](){four29<K,4,G,U,true><<<Rows/(4*G),dim3(32,4*G)>>>(w,x,K,out,Rows);}})
            FOUR(1,1);FOUR(1,2);FOUR(2,1);FOUR(2,2);
#undef FOUR
        }
    }
    std::vector<float> a(Rows*N),b(Rows*N);
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    bool first=true;
    for(auto &t:tests){
        CUDA_CHECK(cudaMemset(out,0xff,size));
        t.launch();
        CUDA_CHECK(cudaMemcpy(b.data(),out,size,cudaMemcpyDeviceToHost));
        for(auto f:b)if(!std::isfinite(f))abort();
        if(first){a=b;first=false;}
        if(memcmp(a.data(),b.data(),size))abort();
    }
    std::mt19937 rng(61);
    for(int round=0;round<rounds;round++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto &t:tests){
            CUDA_CHECK(cudaEventRecord(start));
            for(int j=0;j<reps;j++)t.launch();
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%s,%d,%d,%d,%s,%d,%.5f,%.4f\n",head?"Q6_K":"Q4_0",K,Rows,N,t.name,round,1000*ms/reps,bytes*double(reps)/ms/1e6);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    fflush(stdout);
}
int main(){
    constexpr int bytes=10*210*248320;
    CUDA_CHECK(cudaMalloc(&w,bytes));CUDA_CHECK(cudaMalloc(&raw,bytes));CUDA_CHECK(cudaMalloc(&alt,bytes));
    CUDA_CHECK(cudaMalloc(&x,4*288*sizeof(block_q8_1)));CUDA_CHECK(cudaMalloc(&out,248320*4));
    init22<<<(bytes+1023)/1024,256>>>((unsigned*)raw,bytes/4);
    init22<<<48,256>>>((unsigned*)x,4*288*sizeof(block_q8_1)/4);
    puts("type,blocks,rows,tokens,variant,round,us,GBs");
#ifndef HEAD29
#define BOTH(K,R) sweep<K,R>();sweep<K,R,4>()
    BOTH(80,1024);BOTH(80,4096);BOTH(80,8192);BOTH(80,9216);BOTH(128,2560);BOTH(288,2560);
#endif
    sweep<10,248320>();
    CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(raw));CUDA_CHECK(cudaFree(alt));
}
