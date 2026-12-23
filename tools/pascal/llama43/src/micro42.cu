#include "direct39.cuh"
#include "planes42.cuh"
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
template<int K,int C> void bench(int rows){
    int count=rows*K;
    size_t bytes=count*sizeof(block_q4_0);
    block_q4_0 *w;
    block_q8_1 *x;
    float *out;uint2 *packed;CUDA_CHECK(cudaMalloc(&packed,bytes));
    CUDA_CHECK(cudaMalloc(&w,bytes));
    CUDA_CHECK(cudaMalloc(&x,C*K*sizeof(*x)));CUDA_CHECK(cudaMalloc(&out,C*rows*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=K*32;
    weight.type=GGML_TYPE_Q4_0;output.ne[0]=rows;
    std::vector<Test> tests;
    auto old=d39::select("q4",GGML_TYPE_Q4_0,K*32,rows);
    if(!old)abort();
    tests.push_back({"native",[&](){for(int c=0;c<C;c++)ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
        (const char*)w,nullptr,(const char*)(x+c*K),out+c*rows,0,rows,1,K*32,0);}});
    tests.push_back({"p41",[&](){for(int c=0;c<C;c++)old(w,x+c*K,out+c*rows,rows,0);}});
#define ONE(R,G,U) tests.push_back({#R #G #U,[&](){p42::run<K,C,R,G,U>(packed,x,out,rows,0);}})
    ONE(1,4,1);ONE(1,4,3);ONE(1,8,2);ONE(2,2,1);ONE(2,4,1);ONE(2,4,3);ONE(2,8,2);
    ONE(4,2,1);ONE(4,4,1);ONE(4,2,2);ONE(4,4,3);ONE(8,2,1);
#undef ONE
    std::vector<float> ref(rows*C),v(rows*C);
    for(int seed:{61,917,7177}){
        init39<<<(count+255)/256,256>>>(w,x,count,C*K,seed);
        p42::pack<<<(count+255)/256,256>>>(w,packed,count);
        for(auto &test:tests){
            CUDA_CHECK(cudaMemset(out,0xff,C*rows*4));
            test.launch();
            CUDA_CHECK(cudaMemcpy(v.data(),out,C*rows*4,cudaMemcpyDeviceToHost));
            for(float f:v)if(!std::isfinite(f))abort();
            if(&test==&tests.front())ref=v;
            if(memcmp(ref.data(),v.data(),C*rows*4)){
                fprintf(stderr,"mismatch %d %d %s\n",K,rows,test.name);abort();
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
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
            printf("%d,%d,%d,%s,%d,%.5f\n",K*32,rows,C,test.name,round,1000*ms/reps);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(packed));CUDA_CHECK(cudaFree(out));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(w));
}
int main(){
    puts("width,rows,cols,variant,round,us");
    bench<80,1>(1024);bench<80,1>(4096);bench<80,1>(8192);bench<80,1>(9216);
    bench<128,1>(2560);bench<288,1>(2560);
    bench<80,2>(1024);bench<80,2>(4096);bench<80,2>(8192);bench<80,2>(9216);
    bench<128,2>(2560);bench<288,2>(2560);
}
