#include "tile38.cuh"
namespace {
template<int D,int Mode,int Merge>
void decode38(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    constexpr auto f=GGML_TYPE_F16;
    using T=decltype(ggml_cuda_fattn_kv_dtype<f>());
    constexpr int C=D==128?2:4, A=D==128?2:1, B=C/A;
    constexpr int X=D==128 && Mode>=4?1:A;
    grid38=flash_attn_tile<D,D,A,B,false,false,f,f,false,false,0>;
    merge38=Merge;
    launch_fattn<D,A,B,T,T>(ctx,dst,flash_attn_tile<D,D,X,C/X,false,false,f,f,false,false,Mode>,
        ggml_cuda_fattn_tile_get_nthreads(f,f,D,D,C,610)/32,0,
        ggml_cuda_fattn_tile_get_nbatch_fa(f,f,D,D,C,610),true,true,false,false,32);
    grid38=nullptr;
    merge38=0;
}
}
