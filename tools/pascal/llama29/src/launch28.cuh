#include "tile28.cuh"
namespace {
template<int X,int G,int Order>
void tile28(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    constexpr auto f=GGML_TYPE_F16;
    int nw=ggml_cuda_fattn_tile_get_nthreads(f,f,256,256,X*G,610)/32;
    int nb=ggml_cuda_fattn_tile_get_nbatch_fa(f,f,256,256,X*G,610);
    using T=decltype(ggml_cuda_fattn_kv_dtype<f>());
    launch_fattn<256,X,G,T,T>(ctx,dst,flash_attn_tile<256,256,X,G,false,false,f,f,false,false,Order>,
        nw,0,nb,true,true,false,false,32);
}
}
