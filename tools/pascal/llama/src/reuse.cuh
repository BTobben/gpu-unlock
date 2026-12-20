#pragma once
#include "tiled.cuh"
// One block processes a tile of 128 positions for one KV head. Pairing two
// speculative positions makes every loaded key and value feed 14 Q heads.
// The per-position softmax and all FP32 reduction orders remain unchanged.
template<bool Quant,int N,bool RegisterQ,int U>
__global__ void reuse11(Inputs a,Split *parts,int step,int ms,int count){
    constexpr int H=7*N;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,h=blockIdx.y;
    const int teams=(count+N-1)/N,first=(blockIdx.x%teams)*N;
    const int nt=gridDim.x/teams, tile=blockIdx.x/teams;
    const int base=tile*128,d0=tid&15;
    __shared__ float q[H][128],prob[H][128],high[H],den[H];
    #pragma unroll
    for(int i=0;i<H;i++){
        int t=first+i/7;
        q[i][tid]=t<count?a.q[t*step+(h*7+i%7)*a.qs+tid]:0.f;
    }
    __syncthreads();
    float regs[H][8];
    if constexpr(RegisterQ){
        #pragma unroll
        for(int i=0;i<H;i++){
            #pragma unroll
            for(int j=0;j<8;j++)regs[i][j]=q[i][2*d0+(j&1)+32*(j/2)];
        }
    }
    #pragma unroll 1
    for(int j=tid/16;j<128;j+=8){
        const unsigned char *k=a.k+h*a.kh+(base+j)*a.ks;
        float z[H]={};
        #pragma unroll
        for(int p=0;p<4;p++){
            int d=d0+p*16;
            float2 key=pairval<Quant>(k,d);
            #pragma unroll
            for(int i=0;i<H;i++){
                float x=RegisterQ?regs[i][p*2]:q[i][2*d];
                float y=RegisterQ?regs[i][p*2+1]:q[i][2*d+1];
                z[i]+=x*key.x;z[i]+=y*key.y;
            }
        }
        #pragma unroll
        for(int i=0;i<H;i++){
            float r=reduce7<16>(z[i]);
            if(d0==0){
                int t=first+i/7;
                float b=t<count?__half2float(a.mask[t*ms+base+j]):-CUDART_INF_F;
                prob[i][j]=r*a.scale+b;
            }
        }
    }
    __syncthreads();
    for(int i=warp;i<H;i+=4){
        float m=-CUDART_INF_F;
        #pragma unroll
        for(int j=lane;j<128;j+=32)m=fmaxf(m,prob[i][j]);
        m=reduce7<32,true>(m);
        float s=0;
        #pragma unroll
        for(int j=lane;j<128;j+=32){
            float p=m==-CUDART_INF_F?0.f:__expf(prob[i][j]-m);
            s+=p;prob[i][j]=p;
        }
        s=reduce7<32>(s);
        if(!lane){high[i]=m;den[i]=s;}
    }
    __syncthreads();
    const int d=tid%64;
    float2 y[H]={};
    #pragma unroll U
    for(int j=tid/64;j<128;j+=2){
        float2 v=pairval<Quant>(a.v+h*a.vh+(base+j)*a.vs,d);
        #pragma unroll
        for(int i=0;i<H;i++){
            float p=prob[i][j];
            y[i].x+=v.x*p;y[i].y+=v.y*p;
        }
    }
    if(tid>=64){
        #pragma unroll
        for(int i=0;i<H;i++){q[i][2*d]=y[i].x;q[i][2*d+1]=y[i].y;}
    }
    __syncthreads();
    if(tid>=64)return;
    #pragma unroll
    for(int i=0;i<H;i++){
        int t=first+i/7;
        if(t<count){
            Split &p=parts[(t*28+h*7+i%7)*nt+tile];
            reinterpret_cast<float2*>(p.out)[d]=make_float2(y[i].x+q[i][2*d],y[i].y+q[i][2*d+1]);
            if(!tid){p.m=high[i];p.s=den[i];}
        }
    }
}
template<bool Q> inline void launch11(int mode,Inputs a,Split *buf,float *out,int n,int qs,int ms,cudaStream_t stream){
    const int nt=a.len/128;
    switch(mode){
#define K(M,N,R,U) case M:reuse11<Q,N,R,U><<<dim3(nt*((n+N-1)/N),4),128,0,stream>>>(a,buf,qs,ms,n);break
        K(1,1,true,4); K(2,2,false,4); K(3,2,true,4); K(4,2,false,2); K(5,2,true,2);
#undef K
#define T(M,U,R,V,I) case M:tiled11<Q,U,R,V,I><<<dim3(nt*n,4),128,0,stream>>>(a,buf,n,qs,ms);break
        T(6,4,2,false,false); T(7,4,2,false,true); T(8,4,1,false,true);
        T(9,8,1,false,false); T(10,4,1,true,false); T(11,4,2,true,true);
        T(12,2,2,false,false); T(13,8,2,false,false);
#undef T
        default:group2x<Q,128,16><<<dim3(nt*n,4),128,0,stream>>>(a,buf,n,qs,ms);
    }
    merge7<8><<<28*n,dim3(32,8),0,stream>>>(buf,out,nt);
}
