// Decode-only attention for the pinned CUDA backend. Incoming tensors stay
// in their native layouts. Other calls go to phase 31 or upstream.
#include "launch42.cuh"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace {
struct Audit32 {
    int launches[2]={},captures[2]={},verified[2]={},misses=0;
    bool trace=std::getenv("TRACE20")!=nullptr;
    ~Audit32(){
        for(int i=0;i<2;++i)
            fprintf(stderr,"P42 depth=%d launches=%d captures=%d verified=%d misses=%d splits=%d\n",
                    8192<<i,launches[i],captures[i],verified[i],misses,last32);
    }
};
thread_local Audit32 a32;
bool shape32(const ggml_tensor *t,int d,int n,int h,ggml_type type){
    return t && t->data && t->type==type && t->ne[0]==d && t->ne[1]==n && t->ne[2]==h && t->ne[3]==1 &&
        t->nb[0]==ggml_type_size(type) && !(t->nb[1]%16 || t->nb[2]%16 || t->nb[3]%16 || (uintptr_t)t->data%16);
}
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    if(!q||!k||q->ne[1]!=1||(k->ne[1]!=8448 && k->ne[1]!=16640))return ref(ctx,dst);
    const int len=k->ne[1], i=len==16640;
    auto &a=a32;
    if(ctx.device!=0 || ggml_cuda_info().devices[ctx.device].cc!=610 ||
       !shape32(q,256,1,16,GGML_TYPE_F32) || !shape32(k,256,len,4,GGML_TYPE_F16) ||
       !shape32(v,256,len,4,GGML_TYPE_F16) || !shape32(m,len,1,1,GGML_TYPE_F16) ||
       !shape32(dst,256,16,1,GGML_TYPE_F32) || !ggml_is_contiguous(dst) ||
       dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||dst->op_params[1]||dst->op_params[2]){
        if(!a.misses++)fprintf(stderr,"P42 fallback len=%d mask=%lld\n",len,m?(long long)m->ne[1]:-1LL);
        return ref(ctx,dst);
    }
    ++a.launches[i];
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(),&status));
    if(status!=cudaStreamCaptureStatusNone)++a.captures[i];
    if(i)decode32<18,true>(ctx,dst);
    else decode32<19,true>(ctx,dst);
    if(a.trace && status==cudaStreamCaptureStatusNone){
        // Never synchronize a capturing stream. The complete vocabulary
        // checks also cover every replay, including the last generated token.
        ggml_cuda_pool_alloc<float> copy(ctx.pool(),4096);
        ggml_tensor original=*dst;
        original.data=copy.get();
        ref(ctx,&original);
        std::vector<float> x(4096),y(4096);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaMemcpy(x.data(),dst->data,16384,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(),original.data,16384,cudaMemcpyDeviceToHost));
        if(memcmp(x.data(),y.data(),16384))GGML_ABORT("P42 attention mismatch");
        for(float f:x)if(!std::isfinite(f))GGML_ABORT("P32 nonfinite output");
        ++a.verified[i];
    }
}
