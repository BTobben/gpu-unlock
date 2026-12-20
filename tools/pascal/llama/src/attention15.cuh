#pragma once
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "common-reduce.cuh"
#include <cfloat>
#include <cstring>
// GP104, Qwen2.5 7B. Match b13525's F32 tile (2 columns, 4 warps,
// 64 positions, two warps per real column and 8 interleaved partitions).
// Long, 256-aligned contexts only. All other cases stay on the original path.
struct View15 {
    const float *q;
    const half *k,*v,*mask;
    int qs,qh,ks,kh,vs,vh,ms,len;
    float scale;
};
// Each warp owns two or four heads. A tile is staged once per KV group.
template<int W> __global__ void dot15(View15 a,float* __restrict__ dots){
    constexpr int H=(7+W-1)/W;
    __shared__ half2 K[32][65];
    __shared__ float Q[7][128];
    int lane=threadIdx.x,warp=threadIdx.y,tid=32*warp+lane;
    int t=blockIdx.z,g=blockIdx.y,b=blockIdx.x*32;
    for(int i=tid;i<32*16;i+=32*W){
        int r=i/16,j=4*(i%16);
        const auto z=*(const uint4*)(a.k+(r+b)*a.ks+g*a.kh+2*j);
        #pragma unroll
        for(int p=0;p<4;p++)K[r][j+p]=((const half2*)&z)[p];
    }
    for(int i=tid;i<7*32;i+=32*W){
        int h=i/32;
        float4 v=*(const float4*)(a.q+t*a.qs+(g*7+h)*a.qh+4*lane);
        *(float4*)(&Q[h][4*lane])=make_float4(v.x*a.scale,v.y*a.scale,v.z*a.scale,v.w*a.scale);
    }
    __syncthreads();
    float prod[H]={};
    #pragma unroll 8
    for(int i=0;i<64;i++){
        float2 k=__half22float2(K[lane][i]);
        #pragma unroll
        for(int j=0;j<H;j++){
            int h=min(warp*H+j,6);
            prod[j]=fmaf(k.x,Q[h][2*i],prod[j]);
            prod[j]=fmaf(k.y,Q[h][2*i+1],prod[j]);
        }
    }
    float mask=__half2float(a.mask[t*a.ms+b+lane]);
    #pragma unroll
    for(int j=0;j<H;j++)if(warp*H+j<7)
        dots[((t*4+g)*7+warp*H+j)*a.len+b+lane]=prod[j]+mask;
}
// Preserve running maxima, per-lane denominator, and order of all reductions.
// No rounding of the probabilities to half. The score buffer is reused in place.
__global__ void soft15(int len,float *dots,float *factors,float2 *meta){
    int h=blockIdx.y,p=blockIdx.x,lane=threadIdx.x,w=threadIdx.y;
    __shared__ float hi[2],sum[2];
    float top=-FLT_MAX/2.f,den=0;
    for(int b=p;b<len/64;b+=8){
        int i=h*len+64*b+w*32+lane;
        float x=dots[i];
        float m=warp_reduce_max<32>(fmaxf(top,x+FATTN_KQ_MAX_OFFSET));
        if(!lane)hi[w]=m;
        __syncthreads();
        float next=fmaxf(hi[0],hi[1]);
        __syncthreads();
        float f=__expf(top-next),z=__expf(x-next);
        top=next;den=fmaf(den,f,z);
        dots[i]=z;
        if(!lane&&!w)factors[h*(len/64)+b]=f;
    }
    den=warp_reduce_sum<32>(den);
    if(!lane)sum[w]=den;
    __syncthreads();
    if(!lane&&!w)meta[h*8+p]=make_float2(top,sum[0]+sum[1]);
}
// Each V component feeds all seven heads in registers. Two independent
// accumulators for even and odd positions are added only after the last tile.
template<int D,int H=7> __global__ void values15(View15 a,const float* __restrict__ dots,
        const float* __restrict__ factors,float* __restrict__ out){
    int x=threadIdx.x,w=threadIdx.y,g=blockIdx.y,p=blockIdx.x,t=blockIdx.z;
    constexpr int sets=(7+H-1)/H;
    int start=(g%sets)*H;g/=sets;
    int h0=(t*4+g)*7+start;
    float acc[H][D]={};
    for(int b=p;b<a.len/64;b+=8){
        #pragma unroll 4
        for(int r=0;r<64;r+=2){
            int pos=b*64+r+w;
            auto ptr=a.v+g*a.vh+pos*a.vs+x*D;
            float v[D];
            if constexpr(D==1)v[0]=__half2float(__ldg(ptr));
            else {float2 pair=__half22float2(__ldg((const half2*)ptr));v[0]=pair.x;v[1]=pair.y;}
            #pragma unroll
            for(int j=0;j<H;j++){
                int h=(h0+j)-(start+j>=7);
                float z=__ldg(dots+h*a.len+pos);
                // b13525 fuses the first addition into the previous tile's
                // rescaling, not into the first value-probability product.
                float f=(r==0)?__ldg(factors+h*(a.len/64)+b):1.f;
                #pragma unroll
                for(int i=0;i<D;i++)if(r==0){
#ifdef INITIAL_ROUNDING
                    acc[j][i]=fmaf(v[i],z,__fmul_rn(acc[j][i],f));
#else
                    acc[j][i]=fmaf(acc[j][i],f,__fmul_rn(v[i],z));
#endif
                }else acc[j][i]=fmaf(v[i],z,acc[j][i]);
            }
        }
    }
    __shared__ float odd[H][128];
    if(w)for(int j=0;j<H;j++)for(int i=0;i<D;i++)odd[j][x*D+i]=acc[j][i];
    __syncthreads();
    if(!w)for(int j=0;j<H;j++)if(start+j<7)for(int i=0;i<D;i++)
        out[((h0+j)*8+p)*128+x*D+i]=acc[j][i]+odd[j][x*D+i];
}
#include "pair15.cuh"
#ifdef PROFILE17
static cudaEvent_t stage17[5];
#define STAMP17(I) CUDA_CHECK(cudaEventRecord(stage17[I],st))
#else
#define STAMP17(I) ((void)0)
#endif
#include "share17.cuh"
static bool attention15(ggml_backend_cuda_context &ctx,ggml_tensor *dst,int mode){
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    float op[3];memcpy(op,dst->op_params,sizeof(op));
    int n=q->ne[1],len=k->ne[1];
    if(!m || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
       q->ne[0]!=128 || n<1 || n>3 || m->ne[1]<n || q->ne[2]!=28 || q->ne[3]!=1 || q->nb[0]!=4 ||
       q->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
       ggml_nelements(dst)!=28*128*n || k->ne[0]!=128 || k->ne[2]!=4 || k->ne[3]!=1 ||
       len<8192 || len%256 || len>16640 || !ggml_are_same_shape(k,v) ||
       k->type!=GGML_TYPE_F16 || v->type!=k->type || k->nb[0]!=2 || v->nb[0]!=2 ||
       m->type!=GGML_TYPE_F16 || m->nb[0]!=2 || m->ne[0]!=len ||
       m->ne[2]!=1 || m->ne[3]!=1 || op[1]!=0 || op[2]!=0)return false;
    for(auto a:{q,k,v,m})for(int i=1;i<4;i++)if(a->nb[i]%16)return false;
    View15 a{(const float*)q->data,(const half*)k->data,(const half*)v->data,(const half*)m->data,
        int(q->nb[1]/4),int(q->nb[2]/4),int(k->nb[1]/2),int(k->nb[2]/2),int(v->nb[1]/2),int(v->nb[2]/2),int(m->nb[1]/2),len,op[0]};
    if(mode==4){pair15(ctx,a,n,(float*)dst->data);return true;}
    auto st=ctx.stream();
    int nh=28*n;
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(),nh*(len+len/64+8*128+16));
    float *d=tmp.get(),*f=d+nh*len,*out=f+nh*(len/64);
    auto meta=(float2*)(out+nh*8*128);
    STAMP17(0);
    if(mode>=7){
        if(n==1)joint17<1>(a,d,f,out,meta,mode,st);
        if(n==2)joint17<2>(a,d,f,out,meta,mode,st);
        if(n==3)joint17<3>(a,d,f,out,meta,mode,st);
    }else{
    if(mode&1)dot15<4><<<dim3(len/32,4,n),dim3(32,4),0,st>>>(a,d);
    else dot15<2><<<dim3(len/32,4,n),dim3(32,2),0,st>>>(a,d);
    STAMP17(1);
    soft15<<<dim3(8,nh),dim3(32,2),0,st>>>(len,d,f,meta);
    STAMP17(2);
    if(mode==5)values15<2,4><<<dim3(8,8,n),dim3(64,2),0,st>>>(a,d,f,out);
    else if(mode==6)values15<2,2><<<dim3(8,16,n),dim3(64,2),0,st>>>(a,d,f,out);
    else if(mode&2)values15<2><<<dim3(8,4,n),dim3(64,2),0,st>>>(a,d,f,out);
    else values15<1><<<dim3(8,4,n),dim3(128,2),0,st>>>(a,d,f,out);
    }
    STAMP17(3);
    launch_fattn_combine_results<128>(ggml_cuda_kernel_launch_params(dim3(n,28),dim3(128),8*sizeof(float2),st),
        out,meta,(float*)dst->data,8);
    STAMP17(4);
    CUDA_CHECK(cudaGetLastError());return true;
}
