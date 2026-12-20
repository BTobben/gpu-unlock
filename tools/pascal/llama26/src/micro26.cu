// Feed the same generated arrays into the two CUDA paths. Check every
// packed byte, including scales and sums, before measuring either path.
#include "common-reduce.cuh"
#include "unary.cuh"
#include "quantize.cuh"
#include <vector>
#include <random>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
namespace ff {
constexpr int N=124,R=9216;
#include "ff26.cuh"
__global__ void activation(const float *a,const float *b,float *dst){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    dst[i]=ggml_cuda_op_silu_single(a[i])*b[i];
}
void run(int n){
    int size=R*n,bytes=size/32*sizeof(block_q8_1);
    std::vector<float> vals(2*size);
    std::mt19937 gen(61+n);
    for(auto &x:vals)x=(int(gen()%2049)-1024)*0x1p-8f;
    std::fill_n(vals.begin(),128,0.f);
    float *a;
    CUDA_CHECK(cudaMalloc(&a,12*size+2*bytes));
    float *b=a+size,*out=b+size;
    void *ref=out+size,*test=(char*)ref+bytes;
    CUDA_CHECK(cudaMemcpy(a,vals.data(),8*size,cudaMemcpyHostToDevice));
    auto launch=[&](int alt){
        if(!alt){
            activation<<<size/256,256>>>(a,b,out);
            if(n==4)quantize_row_q8_1_cuda(out,GGML_TYPE_F32,ref,R,R,size,size,R,n,1,1,0);
            else quantize_mmq_q8_1_cuda(out,GGML_TYPE_F32,nullptr,ref,GGML_TYPE_Q4_0,R,R,size,size,R,n,1,1,0);
        }else if(n==4)silu_row<<<size/256,256>>>(a,b,(block_q8_1*)test);
        else silu_pack<<<size/512,128>>>((float4*)a,(float4*)b,(block_q8_1_mmq*)test,n);
        CUDA_CHECK(cudaGetLastError());
    };
    launch(0);launch(1);
    std::vector<unsigned char> data(2*bytes);
    CUDA_CHECK(cudaMemcpy(data.data(),ref,2*bytes,cudaMemcpyDeviceToHost));
    for(int i=0;i<bytes;i++)if(data[i]!=data[i+bytes]){
        fprintf(stderr,"mismatch at %d/%d, rows=%d\n",i,bytes,n);exit(1);
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    float us[2][15];
    for(int i=0;i<15;i++)for(int j=0;j<2;j++){
        int id=j^(i%2);
        CUDA_CHECK(cudaEventRecord(start));
        for(int k=0;k<32;k++)launch(id);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));us[id][i]=ms*1000/32;
    }
    for(auto &v:us)std::sort(v,v+15);
    printf("ffn,%d,%d,%.3f,%.3f\n",n,bytes,us[0][7],us[1][7]);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(a));
}
}
namespace att {
constexpr int N=64,Qbytes=4096*4,KVbytes=1024*2,X=N*(Qbytes+2*KVbytes);
#include "snapshot26.cuh"
template<int L> void probe(){
    char *buf;
    CUDA_CHECK(cudaMalloc(&buf,2*X+L*N*2+4));
    char *mask=buf+2*X;
    int *flag=(int*)(mask+L*N*2);
    CUDA_CHECK(cudaMemset(buf,0,2*X));
    std::vector<unsigned short> m(L*N);
    for(int r=0;r<N;r++)for(int j=L-128+r+1;j<L;j++)m[r*L+j]=0xfc00;
    CUDA_CHECK(cudaMemcpy(mask,m.data(),2*L*N,cudaMemcpyHostToDevice));
    int count=0;
    auto check=[&](int expected){
        CUDA_CHECK(cudaMemset(flag,0,4));
        snapshot26<L><<<(X/16+N*(L/8))/128,128>>>(
            {buf,Qbytes,256*4},{buf+N*Qbytes,KVbytes,256*2},{buf+N*(Qbytes+KVbytes),KVbytes,256*2},
            {mask,L*2,0},(uint4*)(buf+X),flag,true);
        CUDA_CHECK(cudaGetLastError());
        int out;
        CUDA_CHECK(cudaMemcpy(&out,flag,4,cudaMemcpyDeviceToHost));
        if(out!=expected){fprintf(stderr,"mask test %d: %d != %d\n",count,out,expected);exit(2);}
        ++count;
    };
    check(0);
    for(int row:{0,31,32,63}){
        for(int p:{row*Qbytes,N*Qbytes+row*KVbytes,N*(Qbytes+KVbytes)+row*KVbytes}){
            CUDA_CHECK(cudaMemset(buf+p,1,1));check(row<32?1:2);check(0);
        }
        for(int col:{0,L-128+row,L-127+row,L-1}){
            int i=row*L+col;
            CUDA_CHECK(cudaMemset(mask+2*i,1,1));check(row<32?4:8);
            CUDA_CHECK(cudaMemcpy(mask+2*i,&m[i],2,cudaMemcpyHostToDevice));check(0);
        }
    }
    CUDA_CHECK(cudaMemset(buf+1,1,1));
    CUDA_CHECK(cudaMemset(mask+2*63*L,1,1));
    check(9);
    printf("attention,%d,%d,,\n",L,count);
    CUDA_CHECK(cudaFree(buf));
}
}
int main(){
    puts("test,tokens,bytes_or_cases,original_us,fused_us");
    for(int n:{4,60,92,124})ff::run(n);
    att::probe<8192>();att::probe<16384>();
}
