#include "k36.cuh"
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
    unsigned char *w,*p,*m;
    CUDA_CHECK(cudaMalloc(&m,count*20));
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

#define FULL(NAME,W,G,R,U) tests.push_back({#NAME,[&](){k35::run<Five,K,1,W,G,R,true,U>(p,a,out,rows,pitch,0);}})
#define RAW(NAME,W,G,R,U) tests.push_back({#NAME,[&](){k35::run<Five,K,1,W,G,R,false,U>(w,a,out,rows,pitch,0);}})
#define META(NAME,W,G,R,U,D) tests.push_back({#NAME,[&](){k36::run<Five,K,W,G,R,U,D>(w,m,a,out,rows,0);}})
    FULL(full4,1,2,4,1);FULL(full2,1,2,2,3);FULL(full42,2,1,4,1);FULL(full24,1,4,2,1);
    RAW(raw4,1,2,4,1);RAW(raw2,1,2,2,3);RAW(raw42,2,1,4,1);RAW(raw24,1,4,2,1);
    META(m4,1,2,4,1,false);META(m2,1,2,2,3,false);META(m42,2,1,4,1,false);META(m24,1,4,2,1,false);
    META(d4,1,2,4,1,true);META(d2,1,2,2,3,true);META(d42,2,1,4,1,true);META(d24,1,4,2,1,true);
#undef FULL
#undef RAW
#undef META
    const int size=rows*N*sizeof(float);
    std::vector<float> ref(rows*N),v(rows*N);
    for(int seed:{61,917,7177}){
        init<Five><<<(count+255)/256,256>>>((Block<Five>*)w,a,count,seed);
        pack<Five>(w,p,count,0);k36::pack<Five,true>(w,m,count,0);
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
    CUDA_CHECK(cudaFree(m));CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(p));CUDA_CHECK(cudaFree(a));CUDA_CHECK(cudaFree(out));
}
int main(){
    puts("type,width,rows,tokens,variant,round,us");
#define B(F,K,R) sweep<F,K,1>(R)
    B(false,4,512);B(false,4,4096);B(false,4,3584);B(false,4,2048);B(false,14,1024);B(false,8,1024);
    B(true,4,6144);B(true,8,1024);
    B(false,8,8192);B(false,8,7680);B(false,8,6144);B(false,8,2048);B(false,8,512);
    B(false,32,2048);B(false,30,2048);
    B(true,8,6144);B(true,8,2048);B(true,8,512);B(true,8,4096);B(true,24,2048);
#define COMMON(F) B(F,10,9216);B(F,10,4096);B(F,10,8192);B(F,10,1024);B(F,16,2560);B(F,36,2560)
    COMMON(false);COMMON(true);
}
