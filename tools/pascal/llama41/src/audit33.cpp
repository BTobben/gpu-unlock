#include <sys/mman.h>
// Read-only sampler audit. Keep the original pointer and contents.
#include "llama.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <unordered_set>
#include <cstring>
extern "C" float *llama_get_logits_ith(llama_context *ctx,int32_t i){
    static auto ref=(decltype(&llama_get_logits_ith))dlsym(RTLD_NEXT,"llama_get_logits_ith");
    if(!ref){fprintf(stderr,"unresolved %s\n",dlerror());abort();}
    float *out=ref(ctx,i);
    if(!out)return out;
    static volatile const char *enabled=[](){
        int sw=open(getenv("SWITCH33"),O_RDONLY|O_CLOEXEC);
        if(sw<0)abort();
        void *ptr=mmap(nullptr,1,PROT_READ,MAP_SHARED,sw,0);
        close(sw);
        if(ptr==MAP_FAILED)abort();
        return static_cast<const char*>(ptr);
    }();
    if(*enabled!='1')return out;
    static int fd=open(getenv("SCORES33"),O_CREAT|O_TRUNC|O_WRONLY|O_CLOEXEC,0600);
    int n=llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    static int vocab=0;
    if(!vocab){vocab=n;fprintf(stderr,"P20 vocab=%d\n",n);}
    if(n!=vocab||n<=0||n>400000||fd<0)abort();
    const char *p=(const char*)out;
    int left=4*n;
    while(left>0){
        auto r=write(fd,p,left);
        if(r<0 && errno==EINTR)continue;
        if(r<=0)abort();
        p+=r;left-=r;
    }
    return out;
}
struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref){fprintf(stderr,"unresolved %s\n",dlerror());abort();}
    static thread_local std::unordered_set<void*> seen;
    if(x->ne[1]==1 && seen.insert(w->data).second)
        fprintf(stderr,"P20 shape %s %d %ld %ld %d %d %d %d\n",w->name,int(w->type),long(w->ne[0]),long(w->ne[1]),!!ids,!!f,int(ggml_is_contiguous(x)),int(ggml_is_contiguous(y)));
    ref(ctx,w,x,ids,y,f);
}
