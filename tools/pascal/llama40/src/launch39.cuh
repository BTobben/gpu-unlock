#include "tile39.cuh"
namespace {
template<int Mode>
void decode39(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    constexpr auto f=GGML_TYPE_F16;
    using T=decltype(ggml_cuda_fattn_kv_dtype<f>());
    constexpr int cols=Mode>=16?8:Mode>=10?4:2;
    grid38=flash_attn_tile<128,128,2,1,false,false,f,f,false,false,0>;
    merge38=2;
    width39=Mode>=8?cols:0;
    launch_fattn<128,2,1,T,T>(ctx,dst,flash_attn_tile<128,128,1,cols,false,false,f,f,false,false,Mode>,
        4,0,64,true,true,false,false,32);
    grid38=nullptr;
    width39=merge38=0;
}
}
