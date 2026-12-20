#pragma once
#include "group.cuh"
#include "selection.cuh"
template<bool quant,int U,int R,bool Quad,bool Interleave,bool Select=false> __global__ void tiled11(Inputs a,Split *parts,int nq=1,int qstep=0,int mstep=0,Plan12 plan={}){
    constexpr int L=16,T=128;
    // Adjacent CTAs read the same KV tile. Each query keeps its own causal mask.
    const int t=blockIdx.x%nq, nt=gridDim.x/nq;
    int tile=blockIdx.x/nq,head=blockIdx.y;
    if constexpr(Interleave){int flat=tile+head*nt;head=flat%4;tile=flat/4;}
    a.q+=t*qstep;a.mask+=t*mstep;
    parts+=t*28*nt;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,h=head,start=(Select?plan.source(tile):tile)*T;
    __shared__ __align__(16) float q[7][128], prob[7][T], high[7],den[7];
    #pragma unroll
    for(int i=0;i<7;i++)q[i][tid]=a.q[(7*h+i)*a.qs+tid];
    __syncthreads();
    #pragma unroll 1
    for(int j=tid/L;j<128;j+=8*R){
        const int row=start+j,d0=tid%L;
        float z[R][7]={};
        #pragma unroll
        for(int d=d0;d<64;d+=L){
            float2 keys[R];
            #pragma unroll
            for(int r=0;r<R;r++)keys[r]=pairval<quant>(a.k+h*a.kh+(row+8*r)*a.ks,d);
            #pragma unroll
            for(int i=0;i<7;i++){
                float x=q[i][2*d],y=q[i][2*d+1];
                #pragma unroll
                for(int r=0;r<R;r++){
                    z[r][i]+=x*keys[r].x; z[r][i]+=y*keys[r].y;
                }
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            float bias=__half2float(a.mask[row+8*r]);
            #pragma unroll
            for(int i=0;i<7;i++){
                float sum=reduce7<L>(z[r][i]);
                if(!d0)prob[i][j+8*r]=sum*a.scale+bias;
            }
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
    if constexpr(Quad){
        // Two warps split even/odd values. Use four adjacent output channels
        // per thread and split the seven query heads between the warp pairs.
        int head0=(warp/2)*4;
        float4 y[4]={};
        #pragma unroll U
        for(int j=warp%2;j<128;j+=2){
            auto v=a.v+h*a.vh+(start+j)*a.vs;
            float2 x=pairval<quant>(v,2*lane),w=pairval<quant>(v,2*lane+1);
            #pragma unroll
            for(int i=0;i<4;i++){
                float p=prob[min(6,head0+i)][j];
                y[i].x+=x.x*p;y[i].y+=x.y*p;y[i].z+=w.x*p;y[i].w+=w.y*p;
            }
        }
        if(warp%2){
            #pragma unroll
            for(int i=0;i<4;i++)if(head0+i<7)reinterpret_cast<float4*>(q[head0+i])[lane]=y[i];
        }
        __syncthreads();
        if(!(warp%2)){
            #pragma unroll
            for(int i=0;i<4;i++)if(head0+i<7){
                Split &p=parts[(h*7+head0+i)*nt+tile];
                float4 v=reinterpret_cast<float4*>(q[head0+i])[lane];
                float2 *o=reinterpret_cast<float2*>(p.out);
                o[lane*2]=make_float2(v.x+y[i].x,v.y+y[i].y);
                o[lane*2+1]=make_float2(v.z+y[i].z,v.w+y[i].w);
                if(!lane){p.m=high[head0+i];p.s=den[head0+i];}
            }
        }
        return;
    }
    float2 y[7]={};
    const int d=tid%64;
    #pragma unroll U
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
