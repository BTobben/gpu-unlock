// Compare the shipping kernels against serial, unpermuted DP4A reference rows.
#include "matrix15.cu"
#include <algorithm>
#include <vector>
bool dispatch15(ggml_backend_cuda_context&,ggml_tensor*){return false;}
bool packed(void*){return false;}
template<bool Q> __global__ void reference14(const void*w,const block_q8_1*x,float*y,int nb){
    int row=blockIdx.x,lane=threadIdx.x,part=threadIdx.y,tid=32*part+lane;
    constexpr int L=Q?16:2;
    float s=0;
    for(int b=tid/L;b<nb;b+=64/L){
        if constexpr(Q)s+=vec_dot_q6_K_q8_1(w,x+8*b,row*nb+b,2*(tid%L));
        else s+=vec_dot_q4_0_q8_1(w,x+b,row*nb+b,2*(tid%L));
    }
    __shared__ float buf[32];if(part)buf[lane]=s;
    __syncthreads();if(part)return;
    auto v=warp_reduce_sum<32,true>(s+buf[lane]);if(!lane)y[row]=v;
}
__device__ unsigned step14(unsigned &z){z^=z<<13;z^=z>>17;z^=z<<5;return z;}
template<class W> __global__ void init14(W*w,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    unsigned z=i+367;
    auto p=(unsigned char*)&w[i];
    for(int j=0;j<sizeof(W);j++)p[j]=step14(z);
    w[i].d=__float2half(((int)(step14(z)%32767)-16383)/500003.f);
}
__global__ void act14(block_q8_1*x,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    unsigned z=i+47;int s=0;
    for(int j=0;j<32;j++){x[i].qs[j]=int(step14(z)%255)-127;s+=x[i].qs[j];}
    float d=(step14(z)%2048+1)/53333.f;
    x[i].ds=__floats2half2_rn(d,d*s);
}
__global__ void equal14(unsigned*a,unsigned*b,int n,int*err){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n&&a[i]!=b[i])atomicAdd(err,1);
}
template<class T>T *alloc14(int n){T*x;CUDA_CHECK(cudaMalloc(&x,size_t(n)*sizeof(T)));return x;}
template<bool Q>void bench14(int k,int rows){
    int nb=k/(Q?256:32),blocks=nb*rows,pitch=GGML_PAD(k,MATRIX_ROW_PADDING)/32,bytes=blocks*(Q?210:18);
    auto a=alloc14<unsigned>(bytes/4),b=alloc14<unsigned>(bytes/4);
    auto x=alloc14<block_q8_1>(pitch*3);auto y=alloc14<float>(rows*3),z=alloc14<float>(rows*3);
    auto err=alloc14<int>(1);
    auto equal=[&](void*p,void*q,int n){
        CUDA_CHECK(cudaMemset(err,0,4));equal14<<<(n+255)/256,256>>>((unsigned*)p,(unsigned*)q,n,err);
        int e;CUDA_CHECK(cudaMemcpy(&e,err,4,cudaMemcpyDeviceToHost));
        if(e){fprintf(stderr,"mismatch %d %d %d of %d\n",k,rows,e,n);exit(3);}
    };
    if(Q)init14<<<(blocks+255)/256,256>>>((block_q6_K*)a,blocks);
    else init14<<<(blocks+255)/256,256>>>((block_q4_0*)a,blocks);
    act14<<<(3*pitch+255)/256,256>>>(x,3*pitch);
    CUDA_CHECK(cudaMemcpy(b,a,bytes,cudaMemcpyDeviceToDevice));
    if(!Q)layout14(2,b,blocks,k,false,0);
    cudaEvent_t start,end;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&end));
    for(int n=1;n<=3;n++){
        auto run=[&](int fast){
            if(!fast){for(int i=0;i<n;i++)reference14<Q><<<rows,dim3(32,2)>>>(a,x+pitch*i,y+rows*i,nb);}
            else if(n==1)launch14<1>(k,rows,b,x,pitch,z,0);
            else if(n==2)launch14<2>(k,rows,b,x,pitch,z,0);
            else launch14<3>(k,rows,b,x,pitch,z,0);
        };
        run(0);run(1);equal(y,z,rows*n);
        float times[2][9];
        for(int it=0;it<9;it++)for(int j=0;j<2;j++){
            int fast=(it+j)%2;
            CUDA_CHECK(cudaEventRecord(start));
            for(int r=0;r<4;r++)run(fast);
            CUDA_CHECK(cudaEventRecord(end));CUDA_CHECK(cudaEventSynchronize(end));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));times[fast][it]=ms*250;
        }
        equal(y,z,rows*n);
        for(auto&t:times)std::sort(t,t+9);
        printf("%d %d %d %d %.3f %.3f %d\n",k,rows,n,bytes,times[0][4],times[1][4],rows*n);fflush(stdout);
    }
    if(!Q)layout14(2,b,blocks,k,true,0);equal(a,b,bytes/4);
    printf("restored %d %d %d\n",k,rows,bytes);
    cudaEventDestroy(start);cudaEventDestroy(end);
    cudaFree(a);cudaFree(b);cudaFree(x);cudaFree(y);cudaFree(z);cudaFree(err);
}
int main(){
    puts("K rows columns bytes serial_us packed_us bit_equal_values");
    bench14<false>(3584,3584);bench14<false>(3584,512);bench14<false>(3584,18944);
    bench14<false>(18944,3584);bench14<true>(3584,152064);
}
