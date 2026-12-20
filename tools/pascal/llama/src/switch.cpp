// Specialised harness, pinned to b13525. One target and one separate draft.
// Switch layout only at the API boundary, outside any CUDA graph capture.
#include "llama-batch.h"
#include "ggml-backend.h"
#include "cuda_runtime.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <chrono>
#include <unordered_set>
const std::vector<std::pair<std::string,ggml_tensor*>>& llama_internal_get_tensor_map(const llama_model*);
void layout14(int,void*,int,int,bool,cudaStream_t);
int selected(int,int,int);
static std::unordered_set<void*> active;
bool packed(void* p){return active.count(p);}
static void check(cudaError_t v){if(v!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(v));abort();}}
static bool single=false;
static thread_local bool is_target=false;
bool target19(){return is_target && single;}
void invalidate19();
#ifdef Q4_ONLY
static constexpr bool native_head=true;
#else
static constexpr bool native_head=false;
#endif
static void transition(llama_context *ctx,bool next) {
    auto model=llama_get_model(ctx);
    is_target=false;
    if(llama_model_n_embd(model)==896 && llama_model_n_layer(model)==24)return; // separate draft model
    if(llama_model_n_embd(model)!=3584 || llama_model_n_layer(model)!=28)abort();
    is_target=true;
    if(next==single)return;
    invalidate19();
    const auto &list=llama_internal_get_tensor_map(llama_get_model(ctx));
    auto t0=std::chrono::steady_clock::now();
    check(cudaDeviceSynchronize());
    int cnt=0;
    for(const auto &[name,t]:list){
        if(name=="token_embd.weight" || !t || !t->buffer || ggml_backend_buffer_is_host(t->buffer)
         || !ggml_is_matrix(t)|| !ggml_is_contiguous(t) || !selected(t->type,t->ne[0],t->ne[1]))continue;
        if(native_head && t->type==GGML_TYPE_Q6_K)continue;
        if(!ggml_backend_dev_name(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)))||
           strcmp(ggml_backend_dev_name(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer))),"CUDA0"))abort();
        if(next){if(!active.insert(t->data).second)continue;}
        else if(!active.erase(t->data))continue;
        layout14(t->type,t->data,ggml_nbytes(t)/ggml_type_size(t->type),t->ne[0],!next,0);cnt++;
    }
    check(cudaDeviceSynchronize());
    if(!next&&!active.empty())abort();
    if(cnt!=(native_head?196:197))abort();
    single=next;
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    fprintf(stderr,"P14 %s tensors=%d ms=%.3f\n",next?"pack":"restore",cnt,ms);
}
int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *batch) {
    static auto fn=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    transition(ctx,batch && (batch->tokens.size()==1 || (getenv("MICRO14") && batch->tokens.size()>0 && batch->tokens.size()<=3)) && type==LLAMA_PROCESS_TYPE_DECODE);
    return fn(ctx,type,batch);
}
int32_t llama_decode(llama_context *ctx,llama_batch b) {
    static auto fn=(decltype(&llama_decode))dlsym(RTLD_NEXT,"llama_decode");
    transition(ctx,b.n_tokens==1 || (getenv("MICRO14") && b.n_tokens>0 && b.n_tokens<=3));
    return fn(ctx,b);
}
