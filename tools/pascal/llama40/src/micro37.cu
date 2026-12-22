#include "head37.cuh"
#include "head34.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <functional>
#include <cstring>
#include <random>
struct Test {const char *name;std::function<void()> launch;};
__global__ void init37(block_q6_K *w,block_q8_1 *x,int count,int k,int seed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    unsigned s=i+seed;
    auto rand=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
    auto p=(unsigned short*)(w+i);
    for(int j=0;j<104;j++)p[j]=rand();
    w[i].d=__float2half(.000001f*(int(rand()%2049)-1024));
    if(i<k*8){
        for(int j=0;j<8;j++)((unsigned*)x[i].qs)[j]=rand();
        x[i].ds=__floats2half2_rn(.00001f*(1+rand()%3000),0);
    }
}
template<int K> void bench(int rows){
    int count=rows*K;
    size_t bytes=count*sizeof(block_q6_K);
    block_q6_K *w,*pack;
    block_q8_1 *x;
    float *out;
    CUDA_CHECK(cudaMalloc(&w,bytes));CUDA_CHECK(cudaMalloc(&pack,bytes));
    CUDA_CHECK(cudaMalloc(&x,K*8*sizeof(*x)));CUDA_CHECK(cudaMalloc(&out,rows*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=K*256;
    weight.type=GGML_TYPE_Q6_K;output.ne[0]=rows;
    std::vector<Test> tests;
    tests.push_back({"native",[&](){ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
        (const char*)w,nullptr,(const char*)x,out,0,rows,1,K*256,0);}});
    tests.push_back({"packed",[&](){head32<32,true,1,2,3,true,true,K><<<rows/2,dim3(32,2)>>>(pack,x,K*8,out);}});
#define ONE(M,G,W,U) tests.push_back({#M #G #W #U,[&](){h37::run<K,M,G,W,U>(w,x,out,rows,0);}})
#define ALL(M) ONE(M,2,1,3);ONE(M,4,1,4);ONE(M,2,2,2);ONE(M,4,2,4);ONE(M,8,1,1)
    ALL(0);ALL(1);ALL(2);
#undef ALL
#undef ONE
    std::vector<float> ref(rows),v(rows);
    for(int seed:{61,917,7177}){
        init37<<<(count+255)/256,256>>>(w,x,count,K,seed);
        store32<32,K><<<(count*105+255)/256,256>>>((const unsigned short*)w,(unsigned short*)pack,rows);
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
    const int reps=4;
    for(int round=0;round<11;round++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto &test:tests){
            CUDA_CHECK(cudaEventRecord(start));
            for(int i=0;i<reps;++i)test.launch();
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%d,%d,%s,%d,%.5f\n",K*256,rows,test.name,round,1000*ms/reps);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(out));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(pack));
}
int main(){
    puts("width,rows,variant,round,us");
    bench<4>(248320);bench<8>(65536);bench<8>(128000);bench<8>(248320);
    bench<10>(248320);bench<14>(152064);bench<16>(248320);
}
