// b13525, one immutable model, one slot. Only the supported, validated
// shapes use a different block mapping. Keep native F16 inputs and F32 sums.
#include "launch28.cuh"
#include <dlfcn.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
namespace {
struct Plan {
    int len=0,n=0,hits=0,misses=0;
    int uses[4]={},checked=0;
    long long floats=0;
    const bool audit=std::getenv("TRACE20")!=nullptr;
    ~Plan(){
        fprintf(stderr,"P27 attention hits=%d misses=%d\n",hits,misses);
        fprintf(stderr,"P28 tiles ref=%d transpose=%d pair=%d group=%d checked=%d floats=%lld\n",
            uses[0],uses[1],uses[2],uses[3],checked,floats);
    }
};
thread_local Plan plan;
bool shape(const ggml_tensor *t,int d,int n,int h,ggml_type type){
    return t && t->type==type && t->ne[0]==d && t->ne[1]==n && t->ne[2]==h && t->ne[3]==1 &&
        t->nb[0]==ggml_type_size(type) && !(t->nb[1]%16 || t->nb[2]%16 || t->nb[3]%16 || (uintptr_t)t->data%16);
}
#include "policy28.cuh"
}
extern "C" void phase27_batch(int base,int n){
    plan.len=base+128;
    plan.n=n;
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    int n=q->ne[1],len=k->ne[1];
    bool prompt=(n==32 || n==60 || n==92) && plan.n==n && plan.len==len && (len==8192 || len==16384);
    if(!prompt)return ref(ctx,dst);
    if(ggml_cuda_info().devices[ctx.device].cc!=610 || !shape(q,256,n,16,GGML_TYPE_F32) ||
       !shape(k,256,len,4,GGML_TYPE_F16)||!shape(v,256,len,4,GGML_TYPE_F16)||
       !shape(m,len,n,1,GGML_TYPE_F16)||!shape(dst,256,16,n,GGML_TYPE_F32)||
       !ggml_is_contiguous(dst)||dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||
       dst->op_params[1]||dst->op_params[2]){
        ++plan.misses;
        return ref(ctx,dst);
    }
    ++plan.hits;
    const int choice=choose28(len,n);
    ++plan.uses[choice];
    switch(choice){
        case 1:tile28<32,1,2>(ctx,dst);break;
        case 2:tile28<16,2,1>(ctx,dst);break;
        case 3:tile28<8,4,1>(ctx,dst);break;
        default:tile28<32,1,0>(ctx,dst);break;
    }
    // Extra work only in the separate score audits. Recompute the same
    // attention tensor with the 32x1 mapping before the next layer uses it.
    if(plan.audit){
        size_t count=ggml_nelements(dst);
        ggml_cuda_pool_alloc<float> copy(ctx.pool(),count);
        ggml_tensor original=*dst;
        original.data=copy.get();
        tile28<32,1,0>(ctx,&original);
        std::vector<float> a(count),b(count);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaMemcpy(a.data(),dst->data,count*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(),original.data,count*sizeof(float),cudaMemcpyDeviceToHost));
        if(memcmp(a.data(),b.data(),count*sizeof(float)))GGML_ABORT("P28 attention mismatch");
        for(float x:a)if(!std::isfinite(x))GGML_ABORT("P28 nonfinite output");
        ++plan.checked;
        plan.floats+=count;
    }
}
