#include "direct39.cuh"
#include "fusion.cuh"
#include <cstring>
#include <vector>
#include <dlfcn.h>
#include "dispatch39.cuh"
#include <unordered_set>
namespace {
struct State39 {
    std::unordered_set<const void*> checked;
    size_t calls=0,rows=0;
    bool trace=getenv("TRACE20")!=nullptr;
    const char* model=getenv("MODEL20");
    ~State39(){
        fprintf(stderr,"P39 direct=%zu checked=%zu floats=%zu copies=0\n",calls,checked.size(),rows);
    }
};
thread_local State39 state;
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    if((w->type!=GGML_TYPE_Q4_0 && w->type!=GGML_TYPE_Q4_1 && w->type!=GGML_TYPE_Q5_K) || ids || f || x->ne[1]!=1 || y->ne[1]!=1 ||
       ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 || !w->data || (uintptr_t)w->data%16 ||
       x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w) ||
       !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_contiguous(w) ||
       !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || w->ne[0]!=x->ne[0] ||
       w->ne[1]!=y->ne[0] || !w->buffer || ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
       strncmp(w->name,"blk.",4))
        return ref(ctx,w,x,ids,y,f);
    const int k=w->ne[0],rows=w->ne[1],pad=GGML_PAD(k,MATRIX_ROW_PADDING);
    auto &s=state;
    auto run=d39::select(s.model,w->type,k,rows);
    if(!run)return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    // x->data need not be materialized when a preceding operation produced Q8_1.
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc((pad/32)*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,1,1,1,st);
        act=tmp.get();
    }
    auto a=(const block_q8_1*)act;
    auto out=(float*)y->data;
    auto native=[&](float *dst){
        ggml_cuda_op_mul_mat_vec_q(ctx,w,x,y,(const char*)w->data,nullptr,(const char*)a,
                                  dst,0,rows,1,pad,st);
    };
    run(w->data,a,out,rows,st);
    ++s.calls;
    CUDA_CHECK(cudaGetLastError());
    if(s.trace && !s.checked.count(w->data)){
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(st,&status));
        if(status!=cudaStreamCaptureStatusNone)return;
        ggml_cuda_pool_alloc<float> reference(ctx.pool(),rows);
        native(reference.get());
        std::vector<float> lhs(rows),rhs(rows);
        size_t bytes=rows*sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(lhs.data(),out,bytes,cudaMemcpyDeviceToHost,st));
        CUDA_CHECK(cudaMemcpyAsync(rhs.data(),reference.get(),bytes,cudaMemcpyDeviceToHost,st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if(memcmp(lhs.data(),rhs.data(),bytes))GGML_ABORT("P39 mismatch %s",w->name);
        for(float v:lhs)if(!std::isfinite(v))GGML_ABORT("P39 nonfinite");
        s.checked.insert(w->data);s.rows+=rows;
    }
}
