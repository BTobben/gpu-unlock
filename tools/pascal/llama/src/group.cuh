// Qwen2.5 7B, decode for a single sequence. One group of seven Q heads
// shares every K/V vector. Each block emits a normalized-softmax numerator,
// sum and local maximum. The second kernel combines disjoint KV ranges.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
struct Inputs {
    const float *q;
    const unsigned char *k,*v;
    const half *mask;
    int qs,ks,kh,vs,vh,len;
    float scale;
};
struct Split {float out[128];float m,s;};
template<bool quant> __device__ __forceinline__ float elem(const unsigned char *p,int d){
    if constexpr(quant){
        p+=34*(d/32);
        return (float)((const signed char*)(p+2))[d%32]*__half2float(*reinterpret_cast<const half*>(p));
    }else return __half2float(reinterpret_cast<const half*>(p)[d]);
}
template<int width,bool maxop=false> __device__ __forceinline__ float reduce7(float a){
    #pragma unroll
    for(int i=width/2;i;i/=2){
        float b=__shfl_xor_sync(0xffffffff,a,i,width);
        if constexpr(maxop)a=fmaxf(a,b);else a+=b;
    }
    return a;
}
template<bool quant,int T,int L> __global__ void group7(Inputs a,Split *parts){
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,h=blockIdx.y,start=blockIdx.x*T;
    __shared__ float q[7][128], prob[7][T], high[7],den[7];
    #pragma unroll
    for(int i=0;i<7;i++)q[i][tid]=a.q[(7*h+i)*a.qs+tid];
    __syncthreads();
    #pragma unroll 1
    for(int j=tid/L;j<T;j+=128/L){
        const int row=start+j, d0=tid%L;
        const unsigned char *k=a.k+h*a.kh+row*a.ks;
        float z[7]={};
        #pragma unroll
        for(int d=d0;d<128;d+=L){
            const float key=elem<quant>(k,d);
            #pragma unroll
            for(int i=0;i<7;i++) z[i]+=q[i][d]*key;
        }
        float bias=__half2float(a.mask[row]);
        #pragma unroll
        for(int i=0;i<7;i++){
            float r=reduce7<L>(z[i]);
            if(d0==0) prob[i][j]=r*a.scale+bias;
        }
    }
    __syncthreads();
    for(int i=warp;i<7;i+=4){
        float m=-CUDART_INF_F;
        #pragma unroll
        for(int j=lane;j<T;j+=32)m=fmaxf(m,prob[i][j]);
        m=reduce7<32,true>(m);
        float s=0;
        #pragma unroll
        for(int j=lane;j<T;j+=32){
            float p=m==-CUDART_INF_F?0.f:__expf(prob[i][j]-m);
            s+=p;prob[i][j]=p;
        }
        s=reduce7<32>(s);
        if(!lane){high[i]=m;den[i]=s;}
    }
    __syncthreads();
    float y[7]={};
    #pragma unroll 8
    for(int j=0;j<T;j++){
        float v=elem<quant>(a.v+h*a.vh+(start+j)*a.vs,tid);
        #pragma unroll
        for(int i=0;i<7;i++) y[i]+=v*prob[i][j];
    }
    #pragma unroll
    for(int i=0;i<7;i++){
        Split &p=parts[(h*7+i)*gridDim.x+blockIdx.x];
        p.out[tid]=y[i];
        if(!tid){p.m=high[i];p.s=den[i];}
    }
}
template<bool quant> __device__ __forceinline__ float2 pairval(const unsigned char *p,int d){
    if constexpr(quant){
        p+=34*(d/16);
        float scale=__half2float(*reinterpret_cast<const half*>(p));
        char2 x=reinterpret_cast<const char2*>(p+2)[d%16];
        return make_float2(float(x.x)*scale,float(x.y)*scale);
    }else return __half22float2(reinterpret_cast<const half2*>(p)[d]);
}
template<bool quant,int T,int L> __global__ void group2x(Inputs a,Split *parts,int nq=1,int qstep=0,int mstep=0){
    // Adjacent CTAs read the same KV tile. Each query keeps its own causal mask.
    const int t=blockIdx.x%nq,tile=blockIdx.x/nq,nt=gridDim.x/nq;
    a.q+=t*qstep;a.mask+=t*mstep;
    parts+=t*28*nt;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,h=blockIdx.y,start=tile*T;
    __shared__ float q[7][128], prob[7][T], high[7],den[7];
    #pragma unroll
    for(int i=0;i<7;i++)q[i][tid]=a.q[(7*h+i)*a.qs+tid];
    __syncthreads();
    #pragma unroll 1
    for(int j=tid/L;j<T;j+=128/L){
        const int row=start+j, d0=tid%L;
        const unsigned char *k=a.k+h*a.kh+row*a.ks;
        float z[7]={};
        #pragma unroll
        for(int d=d0;d<64;d+=L){
            const float2 key=pairval<quant>(k,d);
            #pragma unroll
            for(int i=0;i<7;i++){
                z[i]+=q[i][2*d]*key.x;
                z[i]+=q[i][2*d+1]*key.y;
            }
        }
        float bias=__half2float(a.mask[row]);
        #pragma unroll
        for(int i=0;i<7;i++){
            float r=reduce7<L>(z[i]);
            if(d0==0) prob[i][j]=r*a.scale+bias;
        }
    }
    __syncthreads();
    for(int i=warp;i<7;i+=4){
        float m=-CUDART_INF_F;
        #pragma unroll
        for(int j=lane;j<T;j+=32)m=fmaxf(m,prob[i][j]);
        m=reduce7<32,true>(m);
        float s=0;
        #pragma unroll
        for(int j=lane;j<T;j+=32){
            float p=m==-CUDART_INF_F?0.f:__expf(prob[i][j]-m);
            s+=p;prob[i][j]=p;
        }
        s=reduce7<32>(s);
        if(!lane){high[i]=m;den[i]=s;}
    }
    __syncthreads();
    float2 y[7]={};
    const int d=tid%64;
    #pragma unroll 4
    for(int j=tid/64;j<T;j+=2){
        float2 v=pairval<quant>(a.v+h*a.vh+(start+j)*a.vs,d);
        #pragma unroll
        for(int i=0;i<7;i++){
            y[i].x+=v.x*prob[i][j]; y[i].y+=v.y*prob[i][j];
        }
    }
    __syncthreads();
    // Query storage is now free. Merge even and odd token accumulators.
    if(tid>=64){
        #pragma unroll
        for(int i=0;i<7;i++){q[i][2*d]=y[i].x;q[i][2*d+1]=y[i].y;}
    }
    __syncthreads();
    if(tid>=64)return;
    #pragma unroll
    for(int i=0;i<7;i++){
        Split &p=parts[(h*7+i)*nt+tile];
        reinterpret_cast<float2*>(p.out)[d]=make_float2(y[i].x+q[i][2*d],y[i].y+q[i][2*d+1]);
        if(!tid){p.m=high[i];p.s=den[i];}
    }
}
template<int W> __global__ void merge7(const Split *parts,float *out,int n){
    int lane=threadIdx.x,warp=threadIdx.y,head=blockIdx.x;
    parts+=head*n;
    __shared__ float sums[W][129],maxima[W];
    float y[4]={},m=-CUDART_INF_F,s=0;
    for(int j=warp;j<n;j+=W){
        auto &p=parts[j];
        float f=p.m, d=p.s;
        float u=fmaxf(m,f);
        float x=s==0?0:__expf(m-u),b=d==0?0:__expf(f-u);
        #pragma unroll
        for(int i=0;i<4;i++)y[i]=y[i]*x+p.out[32*i+lane]*b;
        m=u;s=s*x+d*b;
    }
    #pragma unroll
    for(int i=0;i<4;i++)sums[warp][32*i+lane]=y[i];
    if(!lane){maxima[warp]=m;sums[warp][128]=s;}
    __syncthreads();
    int d=32*warp+lane;
    if(d>=128)return;
    float peak=-CUDART_INF_F;
    #pragma unroll
    for(int j=0;j<W;j++)peak=fmaxf(peak,maxima[j]);
    float num=0,den=0;
    #pragma unroll
    for(int j=0;j<W;j++){
        float w=sums[j][128]>0?__expf(maxima[j]-peak):0;
        num+=sums[j][d]*w;den+=sums[j][128]*w;
    }
    out[head*128+d]=den>0?num/den:0;
}
#include "short.cuh"
template<bool quant> inline void group_launch(int mode,Inputs a,Split *buf,float *out,cudaStream_t stream){
    if(mode>=13){
        if(a.len!=256)abort();
#define H(M,W,L) case M:direct7<quant,W,L><<<28,W*32,0,stream>>>(a,out);return
        switch(mode){H(13,4,8);H(14,8,8);H(15,8,16);H(16,16,16);default:abort();}
#undef H
    }
    int n=0;
#define G(M,T,L) case M:n=a.len/T;group7<quant,T,L><<<dim3(n,4),128,0,stream>>>(a,buf);break
    switch(mode){
        G(1,32,8);G(2,64,8);G(3,128,8);G(4,64,4);G(5,64,16);G(6,128,16);
#define D(M,T,L) case M:n=a.len/T;group2x<quant,T,L><<<dim3(n,4),128,0,stream>>>(a,buf);break
        D(7,32,8);D(8,64,8);D(9,128,8);D(10,32,16);D(11,64,16);D(12,128,16);
#undef D
        default:abort();
    }
#undef G
    merge7<8><<<28,dim3(32,8),0,stream>>>(buf,out,n);
}
