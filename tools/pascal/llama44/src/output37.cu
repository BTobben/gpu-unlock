#include "head37.cuh"
#include "fusion.cuh"
#include <cstring>
#include <vector>
#include <dlfcn.h>
#include "dispatch37.cuh"
#ifdef PACK37
#include "head34.cuh"
#endif

namespace {
struct State37 {
    const void *src=nullptr;
    void *copy=nullptr;
    size_t calls=0,bytes=0,tests=0,rows=0;
    const char *path="unused";
    ~State37(){
        fprintf(stderr,"P37 variant=%s calls=%zu bytes=%zu tests=%zu floats=%zu\n",path,calls,bytes,tests,rows);
    }
};
thread_local State37 state;
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    if(w->type!=GGML_TYPE_Q6_K || ids || f || x->ne[1]!=1 || y->ne[1]!=1 ||
       ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 || !w->data || (uintptr_t)w->data%16 ||
       x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w) ||
       !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_contiguous(w) ||
       !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || w->ne[0]!=x->ne[0] ||
       w->ne[1]!=y->ne[0] || !w->buffer || ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
       (strcmp(w->name,"token_embd.weight") && strcmp(w->name,"output.weight")))
        return ref(ctx,w,x,ids,y,f);
    const int k=w->ne[0],rows=w->ne[1],pad=GGML_PAD(k,MATRIX_ROW_PADDING);
    auto plan=h37::select(getenv("MODEL20"),k,rows);
    if(!plan.name)return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    auto &s=state;
#ifdef PACK37
    // A separate frozen control for the 7B shape missing in phase 36.
    if(k!=3584 || rows!=152064 || (s.src && s.src!=w->data))return ref(ctx,w,x,ids,y,f);
    if(!s.copy){
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(st,&status));
        if(status!=cudaStreamCaptureStatusNone)return ref(ctx,w,x,ids,y,f);
        size_t free,total,bytes=ggml_nbytes(w);
        CUDA_CHECK(cudaMemGetInfo(&free,&total));
        if(free<bytes+(1024ull<<20))return ref(ctx,w,x,ids,y,f);
        cudaError_t err=cudaMalloc(&s.copy,bytes);
        if(err==cudaErrorMemoryAllocation){cudaGetLastError();return ref(ctx,w,x,ids,y,f);}
        CUDA_CHECK(err);
        s.src=w->data;s.bytes=bytes;
        store32<32,14><<<(rows*14*105+255)/256,256,0,st>>>((const unsigned short*)w->data,(unsigned short*)s.copy,rows);
        CUDA_CHECK(cudaGetLastError());
    }
#endif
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
#ifdef PACK37
    s.path="packed";
    head32<32,true,1,2,3,true,true,14><<<rows/2,dim3(32,2),0,st>>>((const block_q6_K*)s.copy,a,pad/32,out);
#else
    s.path=plan.name;
    if(plan.run)plan.run(w->data,a,out,rows,st);
    else native(out);
#endif
    ++s.calls;
    CUDA_CHECK(cudaGetLastError());
    if(getenv("TRACE20") && s.tests<3){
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
        if(memcmp(lhs.data(),rhs.data(),bytes))GGML_ABORT("P37 mismatch %s",w->name);
        for(float v:lhs)if(!std::isfinite(v))GGML_ABORT("P37 nonfinite");
        ++s.tests;s.rows+=rows;
    }
}
