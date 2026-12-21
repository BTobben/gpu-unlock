#include "tile24.cuh"
#include <dlfcn.h>
#include <cstring>
namespace {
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
// Keep the original 124-query split-K reduction across the smaller batches.
namespace {
struct Plan {
    int len=0,n=0,hits=0,misses=0;
    ~Plan(){fprintf(stderr,"P27 attention hits=%d misses=%d\n",hits,misses);}
};
thread_local Plan plan;
}
extern "C" void phase27_batch(int base,int n){
    plan.len=base+128;
    plan.n=n;
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    int n=plan.n,len=plan.len;
    if((n!=32 && n!=60 && n!=92) || (len!=8192 && len!=16384))return ref(ctx,dst);
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    if(ggml_cuda_info().devices[ctx.device].cc!=610 || !shape(q,256,n,16,GGML_TYPE_F32) ||
       !shape(k,256,len,4,GGML_TYPE_F16)||!shape(v,256,len,4,GGML_TYPE_F16)||
       !shape(m,len,n,1,GGML_TYPE_F16)||!shape(dst,256,16,n,GGML_TYPE_F32)||
       !ggml_is_contiguous(dst)||dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||
       dst->op_params[1]||dst->op_params[2]){
        ++plan.misses;
        return ref(ctx,dst);
    }
    ++plan.hits;
    suffix(ctx,dst,0);
}
