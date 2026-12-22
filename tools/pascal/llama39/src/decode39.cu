// Decode-only attention for the pinned CUDA backend. Incoming tensors stay
// in their native layouts. Other calls go to phase 31 or upstream.
#include "launch39.cuh"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "attplan39.cuh"
namespace {
struct Audit39 {
    int launches[2]={},captures[2]={},verified[2]={},misses=0;
    bool trace=std::getenv("TRACE20")!=nullptr;
    ~Audit39(){
        for(int i=0;i<2;++i)
            fprintf(stderr,"P39 depth=%d launches=%d captures=%d verified=%d misses=%d splits=%d\n",
                    8192<<i,launches[i],captures[i],verified[i],misses,last38);
    }
};
thread_local Audit39 a39;
bool shape39(const ggml_tensor *t,int d,int n,int h,ggml_type type){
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
    const char *model=getenv("MODEL20");
    if(!model || strcmp(model,"q7"))return ref(ctx,dst);
    const int d=128,h=28,count=d*h;
    auto &a=a39;
    if(ctx.device!=0 || ggml_cuda_info().devices[ctx.device].cc!=610 ||
       !shape39(q,d,1,h,GGML_TYPE_F32) || !shape39(k,d,len,4,GGML_TYPE_F16) ||
       !shape39(v,d,len,4,GGML_TYPE_F16) || !shape39(m,len,1,1,GGML_TYPE_F16) ||
       !shape39(dst,d,h,1,GGML_TYPE_F32) || !ggml_is_contiguous(dst) ||
       dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||dst->op_params[1]||dst->op_params[2]){
        if(!a.misses++)fprintf(stderr,"P39 fallback len=%d mask=%lld\n",len,m?(long long)m->ne[1]:-1LL);
        return ref(ctx,dst);
    }
    ++a.launches[i];
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(),&status));
    if(status!=cudaStreamCaptureStatusNone)++a.captures[i];
    apply39(ctx,dst,d,len);
    if(a.trace && status==cudaStreamCaptureStatusNone){
        // Never synchronize a capturing stream. The complete vocabulary
        // checks also cover every replay, including the last generated token.
        ggml_cuda_pool_alloc<float> copy(ctx.pool(),count);
        ggml_tensor original=*dst;
        original.data=copy.get();
        ref(ctx,&original);
        std::vector<float> x(count),y(count);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaMemcpy(x.data(),dst->data,count*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(),original.data,count*sizeof(float),cudaMemcpyDeviceToHost));
        if(memcmp(x.data(),y.data(),count*sizeof(float)))GGML_ABORT("P39 attention mismatch");
        for(float f:x)if(!std::isfinite(f))GGML_ABORT("P39 nonfinite output");
        ++a.verified[i];
    }
}
