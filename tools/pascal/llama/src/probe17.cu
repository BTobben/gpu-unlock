#ifdef PROFILE17
#include "plan17.h"
#endif
#include <math_constants.h>
#include "attention15.cuh"
#include <vector>
#include <algorithm>
#include <cstdio>
template<class T>T *alloc(int n){T*p;CUDA_CHECK(cudaMalloc(&p,n*sizeof(T)));return p;}
__global__ void init(float*q,half*k,half*v,half*m,int len,int z){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    unsigned s=(i+z)*2654435761u;
    s^=s<<13;s^=s>>17;s^=s<<5;
    if(i<3*3584)q[i]=(int(s%16001)-8000)*.00031f;
    if(i<3*len)m[i]=__float2half(i%len<=len-256+z%128+i/len?0.f:-CUDART_INF_F);
    k[i]=__float2half((int(s%16381)-8190)*.00019f);
    v[i]=__float2half((int(s%23981)-11990)*.00013f);
}
ggml_tensor tensor(ggml_type t,void*p,int a,int b,int c){
    ggml_tensor v{};v.type=t;v.data=p;
    v.ne[0]=a;v.ne[1]=b;v.ne[2]=c;v.ne[3]=1;
    v.nb[0]=ggml_type_size(t);for(int i=1;i<4;i++)v.nb[i]=v.nb[i-1]*v.ne[i-1];
    return v;
}
int main(){
    CUDA_CHECK(cudaSetDevice(0));ggml_cuda_info();
    ggml_backend_cuda_context ctx(0);
    auto st=ctx.stream();
    auto q=alloc<float>(3*3584),y=alloc<float>(3*3584);
    auto k=alloc<half>(16640*512),v=alloc<half>(16640*512),m=alloc<half>(16640*3);
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
#ifdef PROFILE17
    for(auto &e:stage17)CUDA_CHECK(cudaEventCreate(&e));
    puts("length columns mode seed diff dot_us softmax_us value_us combine_us");
    for(int seed:{0,87,239,511})for(int len:{8448,16640})for(int n:{1,2,3}){
        init<<<len*2,256,0,st>>>(q,k,v,m,len,seed);
#else
    puts("length columns mode diff max_abs us");
    for(int len:{8192,8448,12544,16384,16640})for(int n:{1,2,3}){
        init<<<len*2,256,0,st>>>(q,k,v,m,len,237+n);
#endif
        auto Q=tensor(GGML_TYPE_F32,q,128,n,28),K=tensor(GGML_TYPE_F16,k,128,len,4),V=tensor(GGML_TYPE_F16,v,128,len,4);
        auto M=tensor(GGML_TYPE_F16,m,len,n,1),Y=tensor(GGML_TYPE_F32,y,128,28,n);
        for(auto p:{&Q,&K,&V}){p->nb[1]=p->ne[2]*p->nb[0]*128;p->nb[2]=128*p->nb[0];}
        Y.src[0]=&Q;Y.src[1]=&K;Y.src[2]=&V;Y.src[3]=&M;Y.op=GGML_OP_FLASH_ATTN_EXT;
        float scale=1.f/sqrtf(128.f);memcpy(Y.op_params,&scale,4);
        auto run=[&](int mode){
            if(mode>=0){if(!attention15(ctx,&Y,mode))abort();return;}
            for(int t=0;t<n;t++){
                auto qq=Q,mm=M,yy=Y;qq.ne[1]=mm.ne[1]=yy.ne[2]=1;
                qq.data=q+t*3584;mm.data=m+t*len;yy.data=y+t*3584;yy.src[0]=&qq;yy.src[3]=&mm;
                ggml_cuda_flash_attn_ext(ctx,&yy);
            }
        };
        std::vector<float> base(n*3584),now(n*3584);
#ifdef PROFILE17
        for(int mode:{-1,5,profile17(n)}){
#else
        for(int mode:{-1,4,5,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23}){
#endif
            CUDA_CHECK(cudaMemsetAsync(y,0xff,n*3584*4,st));run(mode);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(now.data(),y,n*3584*4,cudaMemcpyDeviceToHost));
            if(mode<0)base=now;
            int err=0;float mx=0;
            for(int i=0;i<3584*n;i++){
                if(!std::isfinite(now[i]) || memcmp(&now[i],&base[i],4))err++;
                mx=fmaxf(mx,fabsf(now[i]-base[i]));
            }
#ifdef PROFILE17
            if(err)abort();
            if(mode<0)continue;
            float t[4][11];
            for(int i=0;i<11;i++){
                run(mode);
                CUDA_CHECK(cudaEventSynchronize(stage17[4]));
                for(int j=0;j<4;j++)CUDA_CHECK(cudaEventElapsedTime(&t[j][i],stage17[j],stage17[j+1]));
            }
            printf("%d %d %d %d %d",len,n,mode,seed,err);
            for(auto &row:t){std::sort(row,row+11);printf(" %.3f",row[5]*1000);}
            puts("");fflush(stdout);
#else
            float times[5];
            for(auto &us:times){
                CUDA_CHECK(cudaEventRecord(a,st));for(int i=0;i<4;i++)run(mode);CUDA_CHECK(cudaEventRecord(b,st));
                CUDA_CHECK(cudaEventSynchronize(b));CUDA_CHECK(cudaEventElapsedTime(&us,a,b));us*=250;
            }
            std::sort(times,times+5);
            printf("%d %d %d %d %.9g %.3f\n",len,n,mode,err,mx,times[2]);fflush(stdout);
#endif
        }
    }
}
