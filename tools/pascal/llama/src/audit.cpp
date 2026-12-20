// Local benchmark only. Copy the full FP32 row at the sampler boundary.
// The untouched pointer goes back to llama.cpp. No sampler modifications.
#include "llama.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
extern "C" float *llama_get_logits_ith(llama_context *ctx,int32_t i){
    static auto ref=(decltype(&llama_get_logits_ith))dlsym(RTLD_NEXT,"llama_get_logits_ith");
    if(!ref)abort();
    float *out=ref(ctx,i);
    if(!out)return out;
    static int fd=open(getenv("TRACE14"),O_CREAT|O_TRUNC|O_WRONLY|O_CLOEXEC,0600);
    int n=llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if(n!=152064 || fd<0)abort();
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
