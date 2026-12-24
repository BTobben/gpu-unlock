"""Private b13525 template. Match the 256-thread serial reduction for 2/4 queries."""
from pathlib import Path
src=Path('llama/ggml/src/ggml-cuda/rope.cu').read_text()
i=src.index('    // Keep the wider launch')
j=src.index('\n}',i)
src=src[:i]+'''    launch_block(std::integral_constant<int, 256>{}, std::true_type{});
'''+src[j:]
src=src.replace('void ggml_cuda_op_rms_norm_mul_rope_fused(', 'static void fused44(')
src+="""
#include <dlfcn.h>
static int active44=0;
static long calls44=0;
extern "C" void rope44_set(int mode){active44=mode;calls44=0;}
extern "C" long rope44_count(){return calls44;}
void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context &ctx,
        ggml_tensor *rms,ggml_tensor *mul,ggml_tensor *rope,ggml_tensor *out){
    static auto ref=(decltype(&ggml_cuda_op_rms_norm_mul_rope_fused))dlsym(RTLD_NEXT,
        "_Z36ggml_cuda_op_rms_norm_mul_rope_fusedR25ggml_backend_cuda_contextP11ggml_tensorS2_S2_S2_");
    if(!ref)abort();
    auto x=rms->src[0];
    if(!active44 || ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 ||
       x->ne[0]!=256 || (x->ne[1]!=16 && x->ne[1]!=4) || (x->ne[2]!=2 && x->ne[2]!=4) ||
       x->ne[3]!=1 || x->type!=GGML_TYPE_F32 || rope->type!=GGML_TYPE_F32 ||
       (out && (out->type!=GGML_TYPE_F16 || out->op!=GGML_OP_SET_ROWS)))
        return ref(ctx,rms,mul,rope,out);
    ++calls44;
    fused44(ctx,rms,mul,rope,out);
}
"""
Path('rope44.cu').write_text(src)
