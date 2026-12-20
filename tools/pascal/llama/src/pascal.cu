// Pascal Q8_0 x Q8_1. One warp per row, four signed DP4As per full iteration.
// Use the same reduction order as the two-warp Pascal MMVQ in b13525.
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

__device__ __forceinline__ float dot8(const block_q8_0 &w, const block_q8_1 &x, int word) {
    int a = __dp4a(get_int_b2(w.qs, word), get_int_b4(x.qs, word), 0);
    a = __dp4a(get_int_b2(w.qs, word+1), get_int_b4(x.qs, word+1), a);
    return (__half2float(w.d) * __low2float(x.ds)) * float(a);
}

template<bool gate, int fixed>
__global__ void pascal_mv(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x, float *__restrict__ y, int n, int dynamic_blocks,
                          const float *bias, const block_q8_0 *g) {
    const int blocks = fixed ? fixed : dynamic_blocks;
    int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n) return;
    unsigned lane = threadIdx.x, word = 2 * (lane & 3);
    w += row * blocks;
    if constexpr (gate) g += row * blocks;
    float sum[2] = {}, gs[2] = {};
    #pragma unroll 2
    for (int i = 0; i < blocks; i += 16) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            int b = i + part*8 + lane/4;
            if (b >= blocks) continue;
            sum[part] += dot8(w[b], x[b], word);
            if constexpr (gate) gs[part] += dot8(g[b], x[b], word);
        }
    }
    float out = warp_reduce_sum<32, true>(sum[0] + sum[1]);
    float gv = 0;
    if constexpr (gate) gv = warp_reduce_sum<32, true>(gs[0] + gs[1]);
    if (lane == 0) {
        if (bias) out += bias[row];
        if constexpr (gate) out *= ggml_cuda_op_silu_single(gv);
        y[row] = out;
    }
}

void pascal_launch(const void *w, const void *x, float *y, int rows, int k, const float *bias,
                   const void *g, cudaStream_t stream) {
    dim3 threads(32, 4);
    int grid = (rows + 3)/4;
    if (g) pascal_mv<true,0><<<grid,threads,0,stream>>>((const block_q8_0 *)w,
        (const block_q8_1 *)x,y,rows,k/32,bias,(const block_q8_0 *)g);
    else {
        const auto run = [&](auto width) {
            pascal_mv<false,decltype(width)::value><<<grid,threads,0,stream>>>(
                (const block_q8_0 *)w,(const block_q8_1 *)x,y,rows,k/32,bias,nullptr);
        };
        switch (k) {
            case 896: run(std::integral_constant<int,28>{}); break;
            case 4096: run(std::integral_constant<int,128>{}); break;
            case 4864: run(std::integral_constant<int,152>{}); break;
            default: run(std::integral_constant<int,0>{});
        }
    }
}

struct Stats {
    long calls=0, eligible=0, used=0, fused=0;
    ~Stats() {
        fprintf(stderr,"PAS_CALLED=%ld ELIGIBLE=%ld CUSTOM=%ld FUSED_GATE=%ld\n",calls,eligible,used,fused);
    }
};
static Stats stats;
bool pascal_dispatch(const ggml_tensor *w, const ggml_tensor *x, const ggml_tensor *ids,
                     ggml_tensor *y, const ggml_cuda_mm_fusion_args_device &f,
                     const void *q, cudaStream_t stream) {
    ++stats.calls;
    if (ids || w->type!=GGML_TYPE_Q8_0 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w)
        || !ggml_is_vector(x) || !ggml_is_vector(y) || !ggml_is_contiguous(w)
        || !ggml_is_contiguous(y) || f.shared_up || f.gate_bias || f.x_scale || f.gate_scale
        || (f.gate && f.glu_op!=GGML_GLU_OP_SWIGLU) || f.x_bias_type!=GGML_TYPE_F32) return false;
    ++stats.eligible;
    static const bool enabled = getenv("PASCAL_Q8") && !strcmp(getenv("PASCAL_Q8"),"1");
    if (!enabled) return false;
    ++stats.used;
    stats.fused += !!f.gate;
    pascal_launch(w->data,q,(float *)y->data,w->ne[1],w->ne[0],(const float *)f.x_bias,f.gate,stream);
    return true;
}
