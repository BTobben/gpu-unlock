// Qwen3.5-4B, CUDA sm_61, b13525. The graph must contain an adjacent
// and exclusive SwiGLU -> quantized down projection. No weight changes.
#include "mm.cuh"
#include "common-reduce.cuh"
#include "unary.cuh"
#include "quantize.cuh"
#include "ggml-impl.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
namespace {
constexpr int R=9216,K=2560,N=124;
struct State {
    ggml_tensor *eligible[32]={};
    int count=0,planned=0,done=0,checked=0,small=0;
    ggml_tensor *pending=nullptr;
    cudaStream_t stream=nullptr;
    ggml_backend_cuda_context *ctx=nullptr;
    ~State(){fprintf(stderr,"P26 FFN planned=%d fused=%d checked=%d small=%d\n",planned,done,checked,small);}
};
thread_local State s;
bool matrix(const ggml_tensor *t,int rows){
    return t && t->type==GGML_TYPE_F32 && t->ne[0]==rows && (t->ne[1]==N || t->ne[1]==4) &&
        ggml_is_matrix(t) && ggml_is_contiguous(t) && !(uintptr_t(t->data)%16);
}
bool weight(const ggml_tensor *w){
    return w && (w->type==GGML_TYPE_Q4_0||w->type==GGML_TYPE_Q4_1||w->type==GGML_TYPE_Q5_K) &&
        w->ne[0]==R && w->ne[1]==K && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
        strstr(w->name,"ffn_down.weight") && ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
void plan(ggml_cgraph *g){
    for(int i=2;i+1<g->n_nodes && s.count<32;++i){
        auto f=g->nodes[i],d=g->nodes[i+1];
        if(f->op!=GGML_OP_GLU||d->ne[1]!=f->ne[1]||!matrix(f,R)||ggml_get_glu_op(f)!=GGML_GLU_OP_SWIGLU||
           f->src[2]||f->src[0]!=g->nodes[i-2]||f->src[1]!=g->nodes[i-1]||
           !matrix(f->src[0],R)||!matrix(f->src[1],R)||f->src[0]->ne[1]!=f->ne[1]||f->src[1]->ne[1]!=f->ne[1]||(f->flags&GGML_TENSOR_FLAG_OUTPUT)||
           d->op!=GGML_OP_MUL_MAT||!matrix(d,K)||d->src[1]!=f||d->src[2]||!weight(d->src[0]))continue;
        bool exclusive=true;
        for(int j=i+2;j<g->n_nodes && exclusive;j++)
            for(auto src:g->nodes[j]->src)if(src==f)exclusive=false;
        if(exclusive)s.eligible[s.count++]=f;
    }
    s.planned+=s.count;
}
// One warp owns 128 values. Keep the 8-thread reduction, roundf and
// packed DS4 layout of quantize_mmq_q8_1 in the pinned CUDA backend.
__global__ void silu_pack(const float4 *gate,const float4 *up,block_q8_1_mmq *dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 a=gate[i],b=up[i];
    float x=ggml_cuda_op_silu_single(a.x)*b.x;
    float y=ggml_cuda_op_silu_single(a.y)*b.y;
    float z=ggml_cuda_op_silu_single(a.z)*b.z;
    float w=ggml_cuda_op_silu_single(a.w)*b.w;
    float m=fmaxf(fmaxf(fmaxf(fabsf(x),fabsf(y)),fabsf(z)),fabsf(w));
#pragma unroll
    for(int j=4;j;j/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    float inv=127.f/m;
    char4 q;
    q.x=roundf(x*inv);q.y=roundf(y*inv);q.z=roundf(z*inv);q.w=roundf(w*inv);
    int sum=int(q.x)+int(q.y)+int(q.z)+int(q.w);
#pragma unroll
    for(int j=4;j;j/=2)sum+=__shfl_xor_sync(0xffffffff,sum,j);
    int row=i/(R/4),chunk=i/32%(R/128),lane=i%32;
    auto &out=dst[chunk*n+row];
    reinterpret_cast<char4*>(out.qs)[lane]=q;
    if(!(lane%8)){
        float d=1.f/inv;
        out.ds4[lane/8]=make_half2(d,d*float(sum));
    }
}
// The final four rows use MMVQ, whose scale and rounding differ.
__global__ void silu_row(const float *gate,const float *up,block_q8_1 *dst){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float x=ggml_cuda_op_silu_single(gate[i])*up[i];
    float m=warp_reduce_max<32>(fabsf(x)),d=m/127.f;
    int8_t q=m==0.f?0:roundf(x/d);
    int sum=warp_reduce_sum<32,true>(int(q));
    dst[i/32].qs[i%32]=q;
    if(!(i%32))dst[i/32].ds=make_half2(d,d*sum);
}
#ifdef VERIFY26
__global__ void compare26(const unsigned *a,const unsigned *b,int *bad,int words){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<words && a[i]!=b[i])atomicExch(bad,1);
}
#endif
}
ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph *g){
    static auto run=(decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async");
    if(!run||s.pending||s.count)abort();
    if(g->n_nodes<500 || strcmp(ggml_backend_name(be),"CUDA0"))return run(be,g);
    for(int i=0;i<g->n_nodes;++i){
        auto t=g->nodes[i];
        if(t->op==GGML_OP_MUL_MAT){
            if(t->ne[1]==N || t->ne[1]==4)plan(g);
            break;
        }
    }
    auto status=run(be,g);
    if(s.pending)abort();
    s.count=0;
    return status;
}
void ggml_cuda_op_swiglu(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_op_swiglu))dlsym(RTLD_NEXT,"_Z19ggml_cuda_op_swigluR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref||s.pending)abort();
    for(int i=0;i<s.count;i++)if(s.eligible[i]==dst && ggml_cuda_info().devices[ctx.device].cc==610){
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(),&capture));
        if(capture!=cudaStreamCaptureStatusNone)break;
        // The next node consumes the result through MMQ on this same
        // stream. No kernel can reuse either input before packing.
        s.pending=dst;
        s.stream=ctx.stream();s.ctx=&ctx;
        return;
    }
    ref(ctx,dst);
}
void quantize_mmq_q8_1_cuda(const void *x,ggml_type xt,const int32_t *ids,void *out,ggml_type wt,
    int64_t k,int64_t a,int64_t b,int64_t c,int64_t pad,int64_t n,int64_t h,int64_t z,cudaStream_t st){
    static auto ref=(decltype(&quantize_mmq_q8_1_cuda))dlsym(RTLD_NEXT,"_Z22quantize_mmq_q8_1_cudaPKv9ggml_typePKiPvS1_llllllllP11CUstream_st");
    if(!ref)abort();
    if(!s.pending)return ref(x,xt,ids,out,wt,k,a,b,c,pad,n,h,z,st);
    auto f=s.pending;
    if(n!=N && n!=N-32 && n!=N-64)abort();
    int offset=R*(N-n);
    if(x!=(float*)f->data+offset||xt!=GGML_TYPE_F32||ids||st!=s.stream||k!=R||a!=R||pad!=R||h!=1||z!=1||
       (wt!=GGML_TYPE_Q4_0 && wt!=GGML_TYPE_Q4_1 && wt!=GGML_TYPE_Q5_K))abort();
    s.pending=nullptr;
    silu_pack<<<R*n/512,128,0,st>>>((const float4*)f->src[0]->data+offset/4,
        (const float4*)f->src[1]->data+offset/4,(block_q8_1_mmq*)out,n);
    CUDA_CHECK(cudaGetLastError());
    ++s.done;
#ifdef VERIFY26
    // Verification build executes the original pair after the fused
    // read, so even in-place activation outputs cannot spoil the test.
    const int bytes=sizeof(block_q8_1_mmq)*n*(R/128);
    void *scratch=nullptr;
    CUDA_CHECK(cudaMalloc(&scratch,bytes+4));
    static auto native=(decltype(&ggml_cuda_op_swiglu))dlsym(RTLD_NEXT,"_Z19ggml_cuda_op_swigluR25ggml_backend_cuda_contextP11ggml_tensor");
    native(*s.ctx,f);
    ref(x,xt,ids,scratch,wt,k,a,b,c,pad,n,h,z,st);
    int *bad=(int*)((char*)scratch+bytes),err=0;
    CUDA_CHECK(cudaMemsetAsync(bad,0,4,st));
    compare26<<<(bytes/4+255)/256,256,0,st>>>((const unsigned*)scratch,(const unsigned*)out,bad,bytes/4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&err,bad,4,cudaMemcpyDeviceToHost,st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(scratch));
    if(err)abort();
    ++s.checked;
#endif
}
void quantize_row_q8_1_cuda(const void *x,ggml_type xt,void *out,
    int64_t k,int64_t a,int64_t b,int64_t c,int64_t pad,int64_t n,int64_t h,int64_t z,cudaStream_t st){
    static auto ref=(decltype(&quantize_row_q8_1_cuda))dlsym(RTLD_NEXT,"_Z22quantize_row_q8_1_cudaPKv9ggml_typePvllllllllP11CUstream_st");
    if(!ref)abort();
    if(!s.pending)return ref(x,xt,out,k,a,b,c,pad,n,h,z,st);
    auto f=s.pending;
    if(f->ne[1]!=4||x!=f->data||xt!=GGML_TYPE_F32||st!=s.stream||k!=R||a!=R||pad!=R||n!=4||h!=1||z!=1)abort();
    s.pending=nullptr;
    silu_row<<<R*4/256,256,0,st>>>((const float*)f->src[0]->data,(const float*)f->src[1]->data,(block_q8_1*)out);
    ++s.small;
    CUDA_CHECK(cudaGetLastError());
    ++s.done;
#ifdef VERIFY26
    // Verification build executes the original pair after the fused
    // read, so even in-place activation outputs cannot spoil the test.
    const int bytes=sizeof(block_q8_1)*n*(R/32);
    void *scratch=nullptr;
    CUDA_CHECK(cudaMalloc(&scratch,bytes+4));
    static auto native=(decltype(&ggml_cuda_op_swiglu))dlsym(RTLD_NEXT,"_Z19ggml_cuda_op_swigluR25ggml_backend_cuda_contextP11ggml_tensor");
    native(*s.ctx,f);
    ref(x,xt,scratch,k,a,b,c,pad,n,h,z,st);
    int *bad=(int*)((char*)scratch+bytes),err=0;
    CUDA_CHECK(cudaMemsetAsync(bad,0,4,st));
    compare26<<<(bytes/4+255)/256,256,0,st>>>((const unsigned*)scratch,(const unsigned*)out,bad,bytes/4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&err,bad,4,cudaMemcpyDeviceToHost,st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(scratch));
    if(err)abort();
    ++s.checked;
#endif
}
