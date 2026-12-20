#include "attention15.cuh"
bool dispatch15(ggml_backend_cuda_context &ctx,ggml_tensor* dst){
#ifdef SINGLE_PROFILE
    return attention15(ctx,dst,dst->src[0]->ne[1]==1?4:2);
#else
    return attention15(ctx,dst,dst->src[0]->ne[1]==1?4:5);
#endif
}
