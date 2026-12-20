#include "attention15.cuh"
#include "plan17.h"
bool dispatch15(ggml_backend_cuda_context &ctx,ggml_tensor* dst){
    int n=dst->src[0]->ne[1];
    if(n<1||n>3)return false;
    return attention15(ctx,dst,profile17(n));
}
