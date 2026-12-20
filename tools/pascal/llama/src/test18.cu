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
        for(int i=0;i<n;i++)reference14<Q><<<rows,dim3(32,2)>>>(a,x+pitch*i,y+rows*i,nb);
        auto run=[&](int mode){
#define EXEC18(N) if constexpr(Q)vocab18<N>(mode,rows,mode>=4?b:a,x,pitch,z,0);else if(k==3584)matrix18<112,N>(mode,rows,b,x,pitch,z,0);else matrix18<592,N>(mode,rows,b,x,pitch,z,0)
            switch(n){case 1:EXEC18(1);break;case 2:EXEC18(2);break;case 3:EXEC18(3);break;}
        };
        if constexpr(Q)plane_layout(b,rows,false,0);
        float times[9][7];
        for(int j=0;j<9;j++){run(j);equal(y,z,rows*n);}
        for(int it=0;it<7;it++)for(int j=0;j<9;j++){
            const int mode=(j+it*4)%9;
            CUDA_CHECK(cudaEventRecord(start));
            for(int r=0;r<3;r++)run(mode);
            CUDA_CHECK(cudaEventRecord(end));CUDA_CHECK(cudaEventSynchronize(end));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));times[mode][it]=ms*1000/3;
        }
        for(int j=0;j<9;j++){
            auto t=times[j];std::sort(t,t+7);
            printf("%d %d %d %d %d %.3f %d\n",k,rows,n,bytes,j,t[3],rows*n);fflush(stdout);
        }
        if constexpr(Q){plane_layout(b,rows,true,0);equal(a,b,bytes/4);}
    }
    if(!Q)layout14(2,b,blocks,k,true,0);equal(a,b,bytes/4);
    printf("restored %d %d %d\n",k,rows,bytes);
    cudaEventDestroy(start);cudaEventDestroy(end);
    cudaFree(a);cudaFree(b);cudaFree(x);cudaFree(y);cudaFree(z);cudaFree(err);
}
int main(){
    puts("K rows columns bytes variant us bit_equal_values");
    bench14<false>(3584,3584);bench14<false>(3584,512);bench14<false>(3584,18944);
    bench14<false>(18944,3584);bench14<true>(3584,152064);
}
