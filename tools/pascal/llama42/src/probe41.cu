#include "common-context.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include <dlfcn.h>
#include <cstring>
#include <cstdio>
enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph *g) {
    static auto run=(decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async");
    if(strcmp(ggml_backend_name(be),"CUDA0"))return run(be,g);
    int n=0;
    for(int i=0;i<g->n_nodes;i++){
        auto t=g->nodes[i];
        if(t->op==GGML_OP_MUL_MAT && t->src[0] && strstr(t->src[0]->name,"ffn_down.weight")){n=t->ne[1];break;}
    }
    if(n!=4&&n!=49&&n!=51)return run(be,g);
    auto ctx=static_cast<ggml_backend_cuda_context*>(be->context);
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a,ctx->stream()));
    auto rc=run(be,g);
    CUDA_CHECK(cudaEventRecord(b,ctx->stream()));CUDA_CHECK(cudaEventSynchronize(b));
    float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);
    fprintf(stderr,"P41 n=%d nodes=%d ms=%.3f\n",n,g->n_nodes,ms);
    return rc;
}
