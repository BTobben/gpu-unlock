#include "aux39.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <functional>
#include <cstring>
#include <random>
struct Test {const char *name;std::function<void()> launch;};
template<typename T> __global__ void init39(T *w,block_q8_1 *x,int count,int k,int seed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    unsigned s=i+seed;
    auto rand=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
    auto p=(unsigned short*)(w+i);
    for(int j=0;j<int(sizeof(T)/2);j++)p[j]=rand();
    w[i].dm=__floats2half2_rn(.00001f*(1+rand()%900),.00001f*(1+rand()%900));
    if(i<k){
        for(int j=0;j<8;j++)((unsigned*)x[i].qs)[j]=rand();
        x[i].ds=__floats2half2_rn(.00001f*(1+rand()%3000),.001f*(int(rand()%4001)-2000));
    }
}
template<bool Five> void bench(){
    using T=std::conditional_t<Five,block_q5_K,block_q4_1>;
    constexpr int rows=2560,K=Five?16:288,width=Five?4096:9216;
    int count=rows*K;
    size_t bytes=count*sizeof(T);
    T *w;
    block_q8_1 *x;
    float *out;
    CUDA_CHECK(cudaMalloc(&w,bytes));
    CUDA_CHECK(cudaMalloc(&x,(width/32)*sizeof(*x)));CUDA_CHECK(cudaMalloc(&out,rows*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=width;
    weight.type=Five?GGML_TYPE_Q5_K:GGML_TYPE_Q4_1;output.ne[0]=rows;
    std::vector<Test> tests;
    tests.push_back({"native",[&](){ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
        (const char*)w,nullptr,(const char*)x,out,0,rows,1,width,0);}});
#define ONE(W,G,R,U) tests.push_back({#W #G #R #U,[&](){if constexpr(Five) aux39::five<W,G,R,U>(w,x,out,rows,0);else aux39::four<W,G,R,U>(w,x,out,rows,0);}})
    ONE(1,2,4,1);ONE(1,2,2,3);ONE(2,1,4,1);ONE(1,4,2,1);ONE(2,2,2,2);
    ONE(2,2,1,3);ONE(2,4,1,2);ONE(1,4,1,3);ONE(1,2,2,1);ONE(2,4,2,2);
#undef ONE
    std::vector<float> ref(rows),v(rows);
    for(int seed:{61,917,7177}){
        init39<<<(count+255)/256,256>>>(w,x,count,width/32,seed);
        for(auto &test:tests){
            CUDA_CHECK(cudaMemset(out,0xff,rows*4));
            test.launch();
            CUDA_CHECK(cudaMemcpy(v.data(),out,rows*4,cudaMemcpyDeviceToHost));
            for(float f:v)if(!std::isfinite(f))abort();
            if(&test==&tests.front())ref=v;
            if(memcmp(ref.data(),v.data(),rows*4)){
                fprintf(stderr,"mismatch %d %d %s\n",K,rows,test.name);abort();
            }
        }
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 rng(61);
    const int reps=16;
    for(int round=0;round<21;round++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto &test:tests){
            CUDA_CHECK(cudaEventRecord(start));
            for(int i=0;i<reps;++i)test.launch();
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%d,%d,%s,%d,%.5f\n",width,rows,test.name,round,1000*ms/reps);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(out));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(w));
}
int main(){
    puts("width,rows,variant,round,us");
    bench<true>();bench<false>();
}
