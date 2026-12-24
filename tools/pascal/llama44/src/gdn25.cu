// Fixed b13525 on sm_61, F32 Gated Delta Net. Preserve the native 8-lane
// column reduction, row order and FP32 update. No change to snapshot layout.
#include "gated_delta_net.cuh"
#include "common-reduce.cuh"
#include <dlfcn.h>
#include <cstdio>
namespace {
struct Layout {
    const float *q,*k,*v,*g,*b,*state;
    float *out,*next;
    int heads,groups,n,q1,q2,v1,v2,b1,b2;
};
struct Counts {
    int split=0,direct=0,other=0,shorts=0;
    ~Counts(){fprintf(stderr,"P25 GDN split=%d direct=%d short=%d other=%d\n",split,direct,shorts,other);}
};
thread_local Counts counts;
__device__ __forceinline__ float norm25(const float *row,float eps){
    const float4 x=((const float4*)row)[threadIdx.x];
    float sum=0.f;
    sum+=x.x*x.x+x.y*x.y+x.z*x.z+x.w*x.w;
    return rsqrtf(warp_reduce_sum<32>(sum)/128+eps);
}
// Calculate the prologue once per head and token instead of once for
// each of the 32 warps processing its 128 state columns.
__global__ void prepare(Layout a,ggml_cuda_gated_delta_net_prologue p,float4 *f){
    int h=blockIdx.x,t=4*blockIdx.y+threadIdx.y;
    if(t>=a.n)return;
    int q=(h%a.groups)*a.q1+t*a.q2;
    float sk=norm25(a.k+q,p.eps);
    float sq=norm25(a.q+q,p.eps);
    int i=h*a.b1+t*a.b2;
    float beta=1.0f/(1.0f+expf(-a.b[i]));
    float alpha=a.g[i]+p.dt[h];
    float glog=((alpha>20.0f)?alpha:log1pf(expf(alpha)))*p.a[h];
    if(!threadIdx.x)f[t*a.heads+h]=make_float4(sk,sq,expf(glog),beta);
}
template<bool Pro>
__global__ void __launch_bounds__(128,2) step(Layout a,const float4 *f,float qks,float scale){
    const int h=blockIdx.x,lane=threadIdx.x&7;
    const int col=(blockIdx.y*blockDim.y+threadIdx.y)*4+threadIdx.x/8;
    const int offset=(h*128+col)*128+lane;
    float s[16];
#pragma unroll
    for(int r=0;r<16;r++)s[r]=a.state[offset+8*r];
    int qbase=(h%a.groups)*a.q1+lane;
    int vbase=h*a.v1+col;
    for(int t=0;t<a.n;++t){
        int iq=qbase+t*a.q2;
        float4 z;
        if constexpr(Pro)z=f[t*a.heads+h];
        else{
            int ib=h*a.b1+t*a.b2;
            z=make_float4(1,1,expf(a.g[ib]),a.b[ib]);
        }
        float k[16],q[16];
#pragma unroll
        for(int r=0;r<16;r++){
            k[r]=a.k[iq+8*r];
            q[r]=a.q[iq+8*r];
            if constexpr(Pro){
                k[r]=(z.x*k[r])*qks;
                q[r]=(z.y*q[r])*qks;
            }
        }
        float kv=0.f;
#pragma unroll
        for(int r=0;r<16;r++)kv+=s[r]*k[r];
        float dot=warp_reduce_sum<8>(kv);
        float delta=(a.v[vbase+t*a.v2]-z.z*dot)*z.w;
        float y=0.f;
#pragma unroll
        for(int r=0;r<16;r++){
            s[r]=z.z*s[r]+k[r]*delta;
            y+=s[r]*q[r];
        }
        float result=warp_reduce_sum<8,true>(y);
        if(lane==0)a.out[(t*a.heads+h)*128+col]=result*scale;
    }
#pragma unroll
    for(int r=0;r<16;r++)a.next[offset+8*r]=s[r];
}
using Cache=ggml_cuda_gated_delta_net_fused_cache;
using Pro=ggml_cuda_gated_delta_net_prologue;
bool run25(ggml_backend_cuda_context &ctx,ggml_tensor *dst,const Cache *cache,const Pro *p){
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],g=dst->src[3],b=dst->src[4],s=dst->src[5];
    if(v->ne[2]<32){++counts.shorts;return false;}
    if(!counts.split&&!counts.direct&&!counts.other)
        fprintf(stderr,"P25 shape H=%ld G=%ld n=%ld S=%ld K=%d replay=%d cache=%d pro=%d type=%d\n",v->ne[1],q->ne[1],v->ne[2],v->ne[0],dst->op_params[0],!!dst->src[6],!!cache,!!p,q->type);
    ++counts.other;
    if(ggml_cuda_info().devices[ctx.device].cc!=610 || v->ne[0]!=128 || v->ne[3]!=1 ||
        v->ne[2]>128 || v->ne[1]>64 || dst->src[6] || dst->op_params[0]!=1 ||
        q->ne[0]!=128 || !ggml_are_same_shape(q,k) || !ggml_are_same_stride(q,k) ||
        q->ne[3]!=1 || q->ne[2]!=v->ne[2] || q->ne[1]<1 || q->ne[1]>v->ne[1] ||
        g->ne[0]!=1 || !ggml_are_same_shape(g,b) || !ggml_is_contiguous(g) ||
        !ggml_is_contiguous(b) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        ggml_nelements(s)!=128*128*v->ne[1] || ggml_nelements(b)!=v->ne[1]*v->ne[2] ||
        (cache && (!cache->data || cache->in_dst[0])))return false;
    // Only the input strides used in the token loop are narrowed to int.
    // The packed destination has a singleton third dimension and a large
    // byte stride there. Output addressing uses contiguous offsets instead.
    if(dst->ne[0]!=128*v->ne[1] || dst->ne[1]!=v->ne[2]+128 || !ggml_is_matrix(dst))return false;
    for(auto x:{q,k,v,g,b,s,dst})if(x->type!=GGML_TYPE_F32 || x->nb[0]!=4)return false;
    for(auto x:{q,k,v,g,b})if(x->nb[1]>1048576 || x->nb[2]>1048576)return false;
    if(!p && v->ne[1]<32)return false;
    if(p && (p->sq1>262144||p->sq2>262144||p->sb1>262144||p->sb2>262144))return false;
    if(!counts.split&&!counts.direct)fprintf(stderr,"P25 activated H=%ld pro=%d n=%ld\n",v->ne[1],!!p,v->ne[2]);
    --counts.other;
    auto ptr=[](ggml_tensor *x){return (float*)x->data;};
    int h=v->ne[1],n=v->ne[2];
    Layout a{p?p->q:ptr(q),p?p->k:ptr(k),ptr(v),p?p->alpha:ptr(g),p?p->beta:ptr(b),ptr(s),
        ptr(dst),cache?cache->data:ptr(dst)+128*h*n,h,int(q->ne[1]),n,
        int(p?p->sq1:q->nb[1]/4),int(p?p->sq2:q->nb[2]/4),int(v->nb[1]/4),int(v->nb[2]/4),
        int(p?p->sb1:b->nb[1]/4),int(p?p->sb2:b->nb[2]/4)};
    auto st=ctx.stream();
    constexpr int warps=4;
    dim3 grid(h,32/warps),block(32,warps);
    const float scale=1.f/sqrtf(128.f);
    if(p){
        ggml_cuda_pool_alloc<float4> params(ctx.pool(),h*n);
        prepare<<<dim3(h,(n+3)/4),dim3(32,4),0,st>>>(a,*p,params.get());
        CUDA_CHECK(cudaGetLastError());
        step<true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);
        ++counts.split;
    }else{
        step<false><<<grid,block,0,st>>>(a,nullptr,1.f,scale);
        ++counts.direct;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
}
void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_op_gated_delta_net))dlsym(RTLD_NEXT,"_Z28ggml_cuda_op_gated_delta_netR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    if(!run25(ctx,dst,nullptr,nullptr))ref(ctx,dst);
}
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context &ctx,ggml_tensor *dst,Cache c){
    static auto ref=(decltype(&ggml_cuda_op_gated_delta_net_fused_cache))dlsym(RTLD_NEXT,"_Z40ggml_cuda_op_gated_delta_net_fused_cacheR25ggml_backend_cuda_contextP11ggml_tensor37ggml_cuda_gated_delta_net_fused_cache");
    if(!ref)abort();
    if(!run25(ctx,dst,&c,nullptr))ref(ctx,dst,c);
}
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context &ctx,ggml_tensor *dst,Cache c,Pro p){
    static auto ref=(decltype(&ggml_cuda_op_gated_delta_net_prologue))dlsym(RTLD_NEXT,"_Z37ggml_cuda_op_gated_delta_net_prologueR25ggml_backend_cuda_contextP11ggml_tensor37ggml_cuda_gated_delta_net_fused_cache34ggml_cuda_gated_delta_net_prologue");
    if(!ref)abort();
    if(!run25(ctx,dst,&c,&p))ref(ctx,dst,c,p);
}
