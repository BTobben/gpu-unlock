#include "head37.cuh"
#include "head43.cuh"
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
template<int C> void bench(int rows){
    constexpr int K=10;
    int count=rows*K;
    size_t bytes=count*sizeof(block_q6_K);
    block_q6_K *w,*pack;
    block_q8_1 *x;
    float *out;
    CUDA_CHECK(cudaMalloc(&w,bytes));CUDA_CHECK(cudaMalloc(&pack,bytes));
    CUDA_CHECK(cudaMalloc(&x,C*K*8*sizeof(*x)));CUDA_CHECK(cudaMalloc(&out,C*rows*sizeof(float)));
    ggml_backend_cuda_context ctx(0);
    ggml_tensor weight={},input={},output={};
    weight.ne[0]=input.ne[0]=K*256;
    weight.type=GGML_TYPE_Q6_K;output.ne[0]=rows;
    std::vector<Test> tests;
    auto native=[&](int n,int c){
        ggml_cuda_op_mul_mat_vec_q(ctx,&weight,&input,&output,
            (const char*)w,nullptr,(const char*)(x+c*80),out+c*rows,0,rows,n,2560,0);
    };
    tests.push_back({"serial",[&](){for(int c=0;c<C;c++)native(1,c);}});
    tests.push_back({"p41",[&](){for(int c=0;c<C;c++)h37::run<10,2,8,1,1>(w,x+c*80,out+c*rows,rows,0);}});
    tests.push_back({"batch",[&](){native(C,0);}});
#define ONE(G,U,P) tests.push_back({#G #U #P,[&](){h43::run<C,G,U,P>(P?pack:w,x,out,rows,0);}})
#define SET(P) ONE(2,1,P);ONE(4,1,P);ONE(8,1,P);ONE(4,3,P);ONE(8,3,P);ONE(2,3,P)
    SET(0);SET(1);
#undef ONE
#undef SET
    std::vector<float> ref(rows*C),v(rows*C);
    int changed[3]={},argdiff[3]={},seedidx=0;
    for(int seed:{61,917,7177}){
        init37<<<(count+255)/256,256>>>(w,x,count,C*K,seed);
        h43::pack(w,pack,rows,0);
        for(auto &test:tests){
            CUDA_CHECK(cudaMemset(out,0xff,rows*C*4));
            test.launch();
            CUDA_CHECK(cudaMemcpy(v.data(),out,rows*C*4,cudaMemcpyDeviceToHost));
            for(float f:v)if(!std::isfinite(f))abort();
            if(&test==&tests.front())ref=v;
            if(!strcmp(test.name,"batch")){
                for(int i=0;i<rows*C;i++)changed[seedidx]+=memcmp(&ref[i],&v[i],4)!=0;
                for(int i=0;i<C;i++){
                    auto top=[&](auto &a){auto p=a.begin()+i*rows;return std::max_element(p,p+rows)-p;};
                    argdiff[seedidx]+=top(ref)!=top(v);
                }
            }else if(memcmp(ref.data(),v.data(),rows*C*4)){
                fprintf(stderr,"mismatch %d %d %s\n",C,rows,test.name);abort();
            }
        }
        seedidx++;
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
            bool batch=!strcmp(test.name,"batch");
            printf("%d,%d,%s,%d,%.5f,%d,%d\n",C,rows,test.name,round,1000*ms/reps,
                   batch?changed[0]+changed[1]+changed[2]:0,batch?argdiff[0]+argdiff[1]+argdiff[2]:0);
        }
    }
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(out));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(pack));
}
int main(){
    puts("cols,rows,variant,round,us,different,topdiff");
    bench<1>(248320);bench<2>(248320);bench<4>(248320);
}
