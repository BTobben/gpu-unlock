"""Generate a private Q8_0-only benchmark translation unit from b13525."""
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text()
# Avoid building kernels for unrelated formats. Keep GGML_ABORT for unsupported ones.
switch = src.index('static void mul_mat_vec_q_switch_type(')
begin = src.index('        case GGML_TYPE_', switch)
q8 = src.index('        case GGML_TYPE_Q8_0:', begin)
end = src.index('            break;', q8) + len('            break;')
default = src.index('        default:', end)
src = src[:begin] + src[q8:end] + '\n' + src[default:]
decl = 'void ggml_cuda_mul_mat_vec_q('
assert src.count(decl) == 1
src = src.replace(decl, '''extern bool pascal_dispatch(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        ggml_tensor *, const ggml_cuda_mm_fusion_args_device &, const void *, cudaStream_t);
''' + decl)
location = '    const int64_t s01 = src0->nb[1] / ts_src0;'
assert src.count(location) == 1
src = src.replace(location, '''    if (pascal_dispatch(src0, src1, ids, dst, fusion_local, src1_q8_1_d, stream)) return;
''' + location)
Path('q8_bench.cu').write_text(src)
