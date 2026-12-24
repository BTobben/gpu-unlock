#include "tile42.cuh"
namespace {
template<int Mode,bool Merge>
void decode32(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    constexpr auto f=GGML_TYPE_F16;
    using T=decltype(ggml_cuda_fattn_kv_dtype<f>());
    grid32=flash_attn_tile<256,256,1,4,false,false,f,f,false,false,0>;
    merge32=Merge;special42=Mode>=15;
    launch_fattn<256,1,4,T,T>(ctx,dst,flash_attn_tile<256,256,1,4,false,false,f,f,false,false,Mode>,
        4,0,32,true,true,false,false,32);
    grid32=nullptr;
    merge32=false;special42=false;
}
}
