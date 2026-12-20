// Single-slot b13525 only. The scheduler assigns a new uid on reallocation.
// Replay only consecutive identical target graphs with their packed layout live.
#include "common-context.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include <dlfcn.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
extern bool target19();
struct Replay19 {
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
    ~Replay19(){fprintf(stderr,"P19 graphs target=%ld captures=%ld replays=%ld\n",calls,captures,hits);}
};
static thread_local Replay19 cache19;
void invalidate19(){cache19.clear();}
enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph *g) {
    static auto run=(decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async");
    if(!run)abort();
    if(!getenv("PASCAL_REPLAY19") || !target19() || strcmp(ggml_backend_name(be),"CUDA0"))return run(be,g);
    auto &s=cache19;
    if(g->n_nodes<500 || !g->uid){s.clear();return run(be,g);}
    ++s.calls;
    if(s.backend!=be || s.graph!=g || s.uid!=g->uid || s.nodes!=g->n_nodes){
        s.clear();s.backend=be;s.graph=g;s.uid=g->uid;s.nodes=g->n_nodes;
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
