#include "k35.cuh"
#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>
#include <cstring>
using namespace k35;
template<bool Five> __global__ void init(Block<Five> *w,block_q8_1 *x,int count,int seed){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=count)return;
    unsigned s=b+seed;
    auto rand=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
    for(int j=0;j<int(sizeof(*w)/4);j++)((unsigned*)&w[b])[j]=rand();
    w[b].dm=__floats2half2_rn(.00001f*(1+rand()%900),.00001f*(1+rand()%900));
    if(b<4*288){
        for(int j=0;j<8;j++)((unsigned*)x[b].qs)[j]=rand();
        x[b].ds=__floats2half2_rn(.00001f*(1+rand()%3000),0);
    }
}
struct Test {const char *name;std::function<void()> launch;};
template<bool Five,int K,int N> void sweep(int rows){
    int count=K*rows, pitch=K*8;
    unsigned char *w,*p;
    block_q8_1 *a;
    float *out;
    CUDA_CHECK(cudaMalloc(&w,count*sizeof(Block<Five>)));
    CUDA_CHECK(cudaMalloc(&p,count*stride<Five>));
    CUDA_CHECK(cudaMalloc(&a,4*288*sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&out,rows*N*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=K*256;
    weight.type=Five?GGML_TYPE_Q5_K:GGML_TYPE_Q4_K;
    output.ne[0]=rows;
    std::vector<Test> tests;
    tests.push_back({"native",[&](){ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
        (const char*)w,nullptr,(const char*)a,out,0,rows,N,K*256,0);}});
    constexpr int NW=N==1?2:4;
#define TRY(NAME,W,G,R,PACK,U) tests.push_back({#NAME,[&](){run<Five,K,N,W,G,R,PACK,U>(PACK?p:w,a,out,rows,pitch,0);}})
    TRY(direct,NW,1,1,false,3);
    TRY(planes,NW,1,1,true,3);
    TRY(two,NW,2,1,true,3);
    TRY(warp,1,4,1,true,2);
    if constexpr(N==1){
        TRY(row2,2,1,2,true,2);
        TRY(group4,2,4,1,true,2);
        TRY(one,1,2,1,true,3);
        TRY(pair,1,2,2,true,1);
        TRY(plain,2,2,1,false,2);
#ifndef FIRST35
        TRY(pair4,1,4,2,true,1);
        TRY(pair8,1,8,2,true,1);
        TRY(pairu2,1,2,2,true,2);
        TRY(pairu3,1,2,2,true,3);
        TRY(dual,2,2,2,true,1);
        TRY(quad,1,2,4,true,1);
        TRY(quad2,2,1,4,true,1);
        TRY(dual1,2,1,2,true,1);
        TRY(small,1,4,1,true,1);
        TRY(wide,1,8,1,true,2);
#endif
    }
#undef TRY
    const int size=rows*N*sizeof(float);
    std::vector<float> ref(rows*N),v(rows*N);
    for(int seed:{61,917,7177}){
        init<Five><<<(count+255)/256,256>>>((Block<Five>*)w,a,count,seed);
        pack<Five>(w,p,count,0);
        for(auto &test:tests){
            CUDA_CHECK(cudaMemset(out,0xff,size));
            test.launch();
            CUDA_CHECK(cudaMemcpy(v.data(),out,size,cudaMemcpyDeviceToHost));
            for(float f:v)if(!std::isfinite(f))abort();
            if(&test==&tests.front())ref=v;
            if(memcmp(ref.data(),v.data(),size)){
                fprintf(stderr,"mismatch %d %d %d %s\n",Five,K,N,test.name);abort();
            }
        }
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 rng(61);
    const int reps=N==1?24:12;
    for(int round=0;round<13;round++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto &t:tests){
            CUDA_CHECK(cudaEventRecord(start));
            for(int i=0;i<reps;i++)t.launch();
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%s,%d,%d,%d,%s,%d,%.5f\n",Five?"Q5_K":"Q4_K",K*256,rows,N,t.name,round,1000*ms/reps);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(p));CUDA_CHECK(cudaFree(a));CUDA_CHECK(cudaFree(out));
}
int main(){
    puts("type,width,rows,tokens,variant,round,us");
#define BENCH(F,K,R) sweep<F,K,1>(R);sweep<F,K,4>(R)
#define ALL(F) BENCH(F,10,9216);BENCH(F,10,1024);BENCH(F,10,4096);BENCH(F,10,8192);BENCH(F,16,2560);BENCH(F,36,2560)
    ALL(false);ALL(true);
}
