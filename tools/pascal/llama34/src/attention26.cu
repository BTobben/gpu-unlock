// Qwen3.5-4B, b13525, one immutable model, one slot, one CUDA device.
// The checkpoint owns the earlier KV prefix. Newly written K,V and Q rows
// must match exactly. Only the canonical causal mask is eligible.
#include "tile24.cuh"
#include <dlfcn.h>
#include <cstring>
namespace {
constexpr int N=64, Qbytes=4096*4, KVbytes=1024*2;
constexpr int X=N*(Qbytes+2*KVbytes), Y=N*Qbytes;
struct Layer {
    char *buf=nullptr;
    void *k=nullptr,*v=nullptr;
    uint64_t gen=0,serial=0;
    int params[GGML_MAX_OP_PARAMS/4]={};
    int past=0,len=0;
    bool valid=false;
};
struct Cache {
    Layer layers[8];
    bool planned=false;
    int count=0,past=0,common=0;
    uint64_t gen=0,serial=0;
    int snapshots=0,h64=0,h32=0,miss=0,other=0;
    ~Cache(){fprintf(stderr,"P26 snapshots=%d\n",snapshots);fprintf(stderr,"P24 attention h64=%d h32=%d misses=%d fallback=%d\n",h64,h32,miss,other);}
};
thread_local Cache c;
// A mismatch in rows 32..63 still permits one complete leading tile.
// Always refresh the snapshot, including on a failed comparison.
// A single grid compares Q, K, V, refreshes the previous snapshot and
// validates the causal F16 mask. Data and mask mismatches have separate
// bit pairs, so a changed row never needs a second mask scan.
struct View26 {const char *base; size_t sr,sh;};
__device__ __forceinline__ void rows26(View26 t,uint4 *out,int i,int width,int stride,int *flag,bool cmp){
    int r=i/stride,h=i%stride/width;
    uint4 a=((const uint4*)(t.base+r*t.sr+h*t.sh))[i%width];
    if(cmp){
        uint4 b=out[i];
        unsigned d=(a.x^b.x)|(a.y^b.y)|(a.z^b.z)|(a.w^b.w);
        if(__any_sync(0xffffffff,d!=0) && threadIdx.x%32==0)atomicOr(flag,r<32?1:2);
    }
    out[i]=a;
}
template<int L>
__global__ void snapshot26(View26 q,View26 k,View26 v,View26 m,uint4 *out,int *flag,bool cmp){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    constexpr int Q=N*Qbytes/16,B=N*KVbytes/16;
    if(i<Q)return rows26(q,out,i,64,1024,flag,cmp);
    if(i<Q+B)return rows26(k,out+Q,i-Q,32,128,flag,cmp);
    if(i<Q+2*B)return rows26(v,out+Q+B,i-Q-B,32,128,flag,cmp);
    i-=Q+2*B;
    int r=i/(L/8),col=(i%(L/8))*8;
    uint4 a=((const uint4*)(m.base+r*m.sr))[col/8];
    // Exactly +0 through the current position and half -inf afterwards.
    bool bad;
    if(col+7<=L-128+r)bad=(a.x|a.y|a.z|a.w)!=0;
    else if(col>L-128+r)bad=((a.x^0xfc00fc00u)|(a.y^0xfc00fc00u)|(a.z^0xfc00fc00u)|(a.w^0xfc00fc00u))!=0;
    else{
        bad=false;
        const auto row=(const unsigned short*)(m.base+r*m.sr);
#pragma unroll
        for(int j=0;j<8;++j)bad|=row[col+j]!=(col+j<=L-128+r?0:0xfc00);
    }
    if(__any_sync(0xffffffff,bad) && threadIdx.x%32==0)atomicOr(flag,r<32?4:8);
}
bool shape(const ggml_tensor *t,int d,int n,int h,ggml_type type){
    return t && t->type==type && t->ne[0]==d && t->ne[1]==n && t->ne[2]==h && t->ne[3]==1 &&
        t->nb[0]==ggml_type_size(type) && !(t->nb[1]%16 || t->nb[2]%16 || (uintptr_t)t->data%16);
}
void suffix(ggml_backend_cuda_context &ctx,ggml_tensor *dst,int skip){
    ggml_tensor y=*dst,q=*y.src[0],m=*y.src[3];
    for(auto p:{&q,&m}){
        p->data=(char*)p->data+p->nb[1]*skip;
        p->ne[1]-=skip;
    }
    y.data=(char*)y.data+y.nb[2]*skip;
    y.ne[2]-=skip;y.nb[3]=y.nb[2]*y.ne[2];
    y.src[0]=&q;y.src[3]=&m;
    // The pinned dispatch for head size 256, GQA 4, >16 queries on Pascal.
    constexpr auto f=GGML_TYPE_F16;
    constexpr int cc=610;
    int nw=ggml_cuda_fattn_tile_get_nthreads(f,f,256,256,32,cc)/32;
    int nb=ggml_cuda_fattn_tile_get_nbatch_fa(f,f,256,256,32,cc);
    using T=decltype(ggml_cuda_fattn_kv_dtype<f>());
    launch_fattn<256,32,1,T,T>(ctx,&y,flash_attn_tile<256,256,32,1,false,false,f,f,false>,
        nw,0,nb,true,true,false,false,32);
}
}
extern "C" void phase24_begin(uint64_t gen,int past,int common){
    c.gen=gen;c.past=past;c.common=common;c.count=0;
    if(gen)++c.serial;
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    // Claim a single bounded arena before optional weight repacking.
    if(!c.planned){
        c.planned=true;
        size_t free,total;
        CUDA_CHECK(cudaMemGetInfo(&free,&total));
        if(free>(512ull<<20)){
            constexpr size_t stride=X+Y+256;
            char *arena=nullptr;
            CUDA_CHECK(cudaMalloc(&arena,8*stride));
            for(int i=0;i<8;i++)c.layers[i].buf=arena+i*stride;
        }
    }
    if(!c.gen || c.count>=8)return ref(ctx,dst);
    auto &e=c.layers[c.count++];
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    const int len=c.past+128;
    if((len!=8192 && len!=16384) || ggml_cuda_info().devices[ctx.device].cc!=610 || !shape(q,256,124,16,GGML_TYPE_F32) ||
       !shape(k,256,len,4,GGML_TYPE_F16)||!shape(v,256,len,4,GGML_TYPE_F16)||
       !shape(m,len,124,1,GGML_TYPE_F16)||!shape(dst,256,16,124,GGML_TYPE_F32)||
       !ggml_is_contiguous(dst)||dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||
       dst->op_params[1]||dst->op_params[2]){
        if(!c.other && m)fprintf(stderr,"P24 shapes q=%ld,%ld,%ld k=%ld,%ld,%ld m=%ld,%ld,%ld y=%ld,%ld,%ld cc=%d\n",q->ne[0],q->ne[1],q->ne[2],k->ne[0],k->ne[1],k->ne[2],m->ne[0],m->ne[1],m->ne[2],dst->ne[0],dst->ne[1],dst->ne[2],ggml_cuda_info().devices[ctx.device].cc);
        ++c.other;e.valid=false;return ref(ctx,dst);
    }
    auto st=ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(st,&capture));
    if(capture!=cudaStreamCaptureStatusNone){++c.other;e.valid=false;return ref(ctx,dst);}
    if(!e.buf){++c.other;return ref(ctx,dst);}
    bool check=e.valid && e.gen==c.gen && e.serial+1==c.serial && c.common>=32 &&
        e.past==c.past && e.len==len && e.k==k->data && e.v==v->data &&
        !memcmp(e.params,dst->op_params,sizeof(e.params));
    int *flag=(int*)(e.buf+X+Y),diff=3;
    CUDA_CHECK(cudaMemsetAsync(flag,0,4,st));
    auto view=[](ggml_tensor *t,int offset){
        return View26{(const char*)t->data+offset*t->nb[1],t->nb[1],t->nb[2]};
    };
    int grid=(X/16+N*(len/8))/128;
    if(len==8192)snapshot26<8192><<<grid,128,0,st>>>(view(q,0),view(k,c.past),view(v,c.past),view(m,0),(uint4*)e.buf,flag,check);
    else snapshot26<16384><<<grid,128,0,st>>>(view(q,0),view(k,c.past),view(v,c.past),view(m,0),(uint4*)e.buf,flag,check);
    ++c.snapshots;
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&diff,flag,4,cudaMemcpyDeviceToHost,st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int skip=!check || (diff&5)?0:diff==0 && c.common>=64?64:32;
    if(skip){
        if(skip==64)++c.h64;else ++c.h32;
        CUDA_CHECK(cudaMemcpyAsync(dst->data,e.buf+X,skip*Qbytes,cudaMemcpyDeviceToDevice,st));
        suffix(ctx,dst,skip);
    }else{++c.miss;ref(ctx,dst);}
    e.valid=(diff&12)==0;e.k=k->data;e.v=v->data;e.serial=c.serial;e.gen=c.gen;e.past=c.past;e.len=len;
    memcpy(e.params,dst->op_params,sizeof(e.params));
    if(e.valid && skip<N)CUDA_CHECK(cudaMemcpyAsync(e.buf+X,dst->data,Y,cudaMemcpyDeviceToDevice,st));
}
