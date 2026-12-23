// Laboratory control. Keep the same causal mask, attending to each query
// separately. The shared KV tensors are read-only and keep their strides.
#include "fattn.cuh"
#include <dlfcn.h>
#include <cstdio>
namespace {
struct Audit {
    unsigned long count[2][2]={};
    ~Audit(){
        for(int i=0;i<2;i++)fprintf(stderr,"P43 split depth=%d pairs=%lu quads=%lu\n",
            8192<<i,count[i][0],count[i][1]);
    }
};
thread_local Audit stats;
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(!ref)abort();
    auto q=dst->src[0],k=dst->src[1],v=dst->src[2],m=dst->src[3];
    if(!q||!k||!v||!m||(q->ne[1]!=2 && q->ne[1]!=4)||
       (k->ne[1]!=8448 && k->ne[1]!=16640))return ref(ctx,dst);
    const int c=q->ne[1],len=k->ne[1];
    if(ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 ||
       q->ne[0]!=256 || q->ne[2]!=16 || q->ne[3]!=1 || q->type!=GGML_TYPE_F32 ||
       k->ne[0]!=256 || k->ne[2]!=4 || k->ne[3]!=1 || k->type!=GGML_TYPE_F16 ||
       !ggml_are_same_shape(k,v) || v->type!=GGML_TYPE_F16 ||
       m->ne[0]!=len || m->ne[1]<c || m->ne[2]!=1 || m->ne[3]!=1 || m->type!=GGML_TYPE_F16 ||
       dst->ne[0]!=256 || dst->ne[1]!=16 || dst->ne[2]!=c || dst->ne[3]!=1 || dst->type!=GGML_TYPE_F32 ||
       dst->src[4]||dst->src[5]||dst->src[6]||dst->src[7]||dst->op_params[1]||dst->op_params[2])
        return ref(ctx,dst);
    ++stats.count[len==16640][c==4];
    for(int i=0;i<c;i++){
        ggml_tensor a=*q,b=*m,d=*dst;
        a.ne[1]=b.ne[1]=d.ne[2]=1;
        a.data=(char*)q->data+i*q->nb[1];
        b.data=(char*)m->data+i*m->nb[1];
        d.data=(char*)dst->data+i*dst->nb[2];
        d.src[0]=&a;d.src[3]=&b;
        ref(ctx,&d);
    }
}
