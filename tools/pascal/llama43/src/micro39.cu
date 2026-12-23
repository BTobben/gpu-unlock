#include "direct39.cuh"
#include "dispatch38.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <functional>
#include <cstring>
#include <random>
struct Test {const char *name;std::function<void()> launch;};
__global__ void init39(block_q4_0 *w,block_q8_1 *x,int count,int k,int seed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    unsigned s=i+seed;
    auto rand=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
    auto p=(unsigned short*)(w+i);
    for(int j=0;j<9;j++)p[j]=rand();
    w[i].d=__float2half(.000001f*(int(rand()%2049)-1024));
    if(i<k){
        for(int j=0;j<8;j++)((unsigned*)x[i].qs)[j]=rand();
        x[i].ds=__floats2half2_rn(.00001f*(1+rand()%3000),.001f*(int(rand()%4001)-2000));
    }
}
template<int K> void bench(int rows){
    int count=rows*K;
    size_t bytes=count*sizeof(block_q4_0);
    block_q4_0 *w;
    block_q8_1 *x;
    float *out;
    CUDA_CHECK(cudaMalloc(&w,bytes));
    CUDA_CHECK(cudaMalloc(&x,K*sizeof(*x)));CUDA_CHECK(cudaMalloc(&out,rows*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=K*32;
    weight.type=GGML_TYPE_Q4_0;output.ne[0]=rows;
    std::vector<Test> tests;
    tests.push_back({"native",[&](){ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
        (const char*)w,nullptr,(const char*)x,out,0,rows,1,K*32,0);}});
    auto old=d38::select("q4",K*32,rows);
    if(!old)abort();
    tests.push_back({"p38",[&](){old(w,x,out,rows,0);}});
#define ONE(M,R,W,G,U) tests.push_back({#M #R #W #G #U,[&](){d39::run<K,M,R,W,G,U>(w,x,out,rows,0);}})
#define ALL(M) ONE(M,4,1,2,2);ONE(M,2,1,4,3);ONE(M,4,2,1,2);ONE(M,2,2,2,2);ONE(M,1,1,4,3);ONE(M,2,1,2,1);ONE(M,2,2,4,3);ONE(M,1,2,4,3)
    ALL(4);ALL(5);ALL(6);ALL(7);ALL(8);ALL(9);
    ONE(0,2,1,4,3);ONE(1,2,1,4,3);ONE(2,2,1,4,3);
    ONE(0,2,2,4,3);ONE(1,2,2,4,3);ONE(2,2,2,4,3);
#undef ALL
#undef ONE
    std::vector<float> ref(rows),v(rows);
    for(int seed:{61,917,7177}){
        init39<<<(count+255)/256,256>>>(w,x,count,K,seed);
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
            printf("%d,%d,%s,%d,%.5f\n",K*32,rows,test.name,round,1000*ms/reps);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(out));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(w));
}
int main(){
    puts("width,rows,variant,round,us");
    bench<80>(1024);bench<80>(4096);bench<80>(8192);bench<80>(9216);
    bench<128>(2560);bench<288>(2560);
}
