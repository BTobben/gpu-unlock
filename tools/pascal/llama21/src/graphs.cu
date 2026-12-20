// Single-slot b13525 only. The scheduler assigns a new uid on reallocation.
// Replay only consecutive identical target graphs with their packed layout live.
#include "common-context.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include <dlfcn.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>

struct Replay20 {
    ggml_backend_t backend=nullptr;
    const ggml_cgraph *graph=nullptr;
    uint64_t uid=0;
    int nodes=0;
    cudaGraphExec_t exec=nullptr;
    long calls=0,hits=0,captures=0;
    void clear(){
        if(exec)CUDA_CHECK(cudaGraphExecDestroy(exec));
        exec=nullptr;uid=0;graph=nullptr;backend=nullptr;
    }
    ~Replay20(){fprintf(stderr,"P20 graphs target=%ld captures=%ld replays=%ld\n",calls,captures,hits);}
};
static thread_local Replay20 cache20;
// Only capture decode with a single column. Restrict to a graph with
// at least one of the model's feed-forward projections on the same GPU.
static bool one(const ggml_cgraph *g) {
    for(int i=0;i<g->n_nodes;++i){
        auto t=g->nodes[i];
        if(t->op==GGML_OP_MUL_MAT && t->src[0] && strstr(t->src[0]->name,"ffn_down.weight"))
            return t->ne[1]==1 && t->ne[2]==1 && t->ne[3]==1;
    }
    return false;
}
enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph *g) {
    static auto run=(decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async");
    if(!run)abort();
    if(strcmp(ggml_backend_name(be),"CUDA0"))return run(be,g);
    auto &s=cache20;
    if(g->n_nodes<500 || !g->uid){s.clear();return run(be,g);}
    ++s.calls;
    if(s.backend!=be || s.graph!=g || s.uid!=g->uid || s.nodes!=g->n_nodes){
        s.clear();if(!one(g))return run(be,g);
        s.backend=be;s.graph=g;s.uid=g->uid;s.nodes=g->n_nodes;
        return run(be,g);
    }
    auto ctx=static_cast<ggml_backend_cuda_context*>(be->context);
    auto stream=ctx->stream();
    if(!s.exec){
        // First pass already warmed the pool. Keep all work on the original stream.
        cudaGraph_t graph=nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        auto status=run(be,g);
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        if(status!=GGML_STATUS_SUCCESS || !graph)abort();
        CUDA_CHECK(cudaGraphInstantiate(&s.exec,graph,0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        ++s.captures;
    }else ++s.hits;
    CUDA_CHECK(cudaGraphLaunch(s.exec,stream));
    return GGML_STATUS_SUCCESS;
}
