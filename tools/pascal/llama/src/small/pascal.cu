// Single-vector K quant experiments for GP104. Reuse b13525's DP4A block
// products. Preserve the reference reduction tree even for the one-warp case.
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "mmvq.cuh"
#include "vecdotq.cuh"
#include <type_traits>

template<int Q> __device__ __forceinline__ float dot(const void * w, const block_q8_1 * x, int b, int i) {
    if constexpr (Q == 6) return vec_dot_q5_0_q8_1(w,x,b,i);
    if constexpr (Q == 7) return vec_dot_q5_1_q8_1(w,x,b,i);
    if constexpr (Q == 8) return vec_dot_q8_0_q8_1(w,x,b,i);
    if constexpr (Q == 12) return vec_dot_q4_K_q8_1(w,x,b,i);
    if constexpr (Q == 13) return vec_dot_q5_K_q8_1(w,x,b,i);
    return vec_dot_q6_K_q8_1(w,x,b,i);
}

template<int Q, int blocks, int warps>
__global__ void pascal_k(const void *__restrict__ w, const block_q8_1 *__restrict__ x,
                         float *__restrict__ y, const float *__restrict__ bias, int rows) {
    constexpr int per_cta = 4/warps;
    unsigned lane=threadIdx.x, row=blockIdx.x*per_cta + threadIdx.y/warps;
    constexpr unsigned group=Q==8?4:(Q<8?2:16), stride=32/group, ratio=Q<=8?1:8;
    unsigned band=lane/group, iqs=(lane%group)*2;
    unsigned start=row*blocks;
    float a=0, b=0;
    if constexpr (warps==1) {
        #pragma unroll 2
        for (int j=0;j<blocks;j+=2*stride) {
            unsigned k=j+band;
            if (k<blocks) a+=dot<Q>(w,x+k*ratio,start+k,iqs);
            if (k+stride<blocks) b+=dot<Q>(w,x+(k+stride)*ratio,start+k+stride,iqs);
        }
        a+=b;
    } else {
        __shared__ float partial[per_cta][32];
        unsigned h=threadIdx.y%2;
        #pragma unroll 2
        for (unsigned k=band+stride*h;k<blocks;k+=2*stride)
            a+=dot<Q>(w,x+k*ratio,start+k,iqs);
        if (h) partial[threadIdx.y/2][lane]=a;
        __syncthreads();
        if (h) return;
        a+=partial[threadIdx.y/2][lane];
    }
    a=warp_reduce_sum<32,true>(a);
    if (!lane) y[row]=bias ? a+bias[row] : a;
}

bool launch_k(int mode, int type, int k, int rows, const void *w, const void *x, float *y,
              const float *bias, cudaStream_t stream) {
    if (rows%4 || rows<4 || (mode!=1 && mode!=2)) return false;
    auto run=[&](auto q, auto nb) {
        constexpr int Q=decltype(q)::value, blocks=decltype(nb)::value;
        const auto *v=static_cast<const block_q8_1 *>(x);
        if (mode==1) pascal_k<Q,blocks,1><<<rows/4,dim3(32,4),0,stream>>>(w,v,y,bias,rows);
        else pascal_k<Q,blocks,2><<<rows/2,dim3(32,4),0,stream>>>(w,v,y,bias,rows);
    };
    auto width=[&](auto q) {
        if constexpr ((decltype(q)::value) < 12) {
            if(k!=896) return false;
            run(q,std::integral_constant<int,28>{});
        } else {
            if(k!=4864) return false;
            run(q,std::integral_constant<int,19>{});
        }
        return true;
    };
    switch(type) {
        case GGML_TYPE_Q5_0: return width(std::integral_constant<int,6>{});
        case GGML_TYPE_Q5_1: return width(std::integral_constant<int,7>{});
        case GGML_TYPE_Q8_0: return width(std::integral_constant<int,8>{});
        case GGML_TYPE_Q4_K: return width(std::integral_constant<int,12>{});
        case GGML_TYPE_Q5_K: return width(std::integral_constant<int,13>{});
        case GGML_TYPE_Q6_K: return width(std::integral_constant<int,14>{});
        default: return false;
    }
}

struct Plan {
    struct Choice {int type,k,n,mode;};
    Choice table[64];
    int n=0;
    long calls=0, used[15]={}, warps[3]={};
    Plan() {
        const char *path=getenv("PASCAL_TABLE");
        if (!path) return;
        FILE *f=fopen(path,"r");
        if (!f) {perror(path); exit(2);}
        while(n<64) {
            auto &r=table[n];
            if (fscanf(f,"%d%d%d%d",&r.type,&r.k,&r.n,&r.mode)!=4) break;
            ++n;
        }
        fclose(f);
    }
    ~Plan() {
        fprintf(stderr,"K_PLAN calls=%ld q4=%ld q5=%ld q6=%ld one=%ld two=%ld q50=%ld q51=%ld q80=%ld\n",
            calls,used[12],used[13],used[14],warps[1],warps[2],used[6],used[7],used[8]);
    }
};
static Plan plan;
bool pascal_dispatch(const ggml_tensor *w, const ggml_tensor *x, const ggml_tensor *ids,
                     ggml_tensor *y,const ggml_cuda_mm_fusion_args_device &f,
                     const void *q,cudaStream_t stream) {
    ++plan.calls;
    if (!plan.n || ids || f.gate || f.shared_up || f.gate_bias || f.x_scale || f.gate_scale
        || f.x_bias_type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w)
        || !ggml_is_vector(x) || !ggml_is_vector(y) || !ggml_is_contiguous(w)
        || !ggml_is_contiguous(y) || w->ne[1]!=y->ne[0]) return false;
    for (int i=0;i<plan.n;i++) {
        const auto &r=plan.table[i];
        if (r.type!=w->type || r.k!=w->ne[0] || r.n!=w->ne[1]) continue;
        if(!launch_k(r.mode,r.type,r.k,r.n,w->data,q,(float*)y->data,(const float*)f.x_bias,stream))
            return false;
        CUDA_CHECK(cudaGetLastError());
        ++plan.used[r.type]; ++plan.warps[r.mode];
        return true;
    }
    return false;
}
