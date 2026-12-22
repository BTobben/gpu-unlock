// K quants on sm_61, b13525, one immutable model per process.
#include "plan36.cuh"
#include "fusion.cuh"
#include "dispatch36.cuh"
#include <dlfcn.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstring>
#include <cstdio>
namespace {
struct State36 {
    std::unordered_map<const void*,void*> table;
    std::unordered_set<const void*> checked;
    size_t direct=0,bytes=0,skips=0,floats=0,calls[2]={};
    ~State36(){
        fprintf(stderr,"P36 tensors=%zu bytes=%zu skips=%zu q4=%zu q5=%zu tests1=%zu floats=%zu direct=%zu\n",
            table.size(),bytes,skips,calls[0],calls[1],checked.size(),floats,direct);
    }
};
thread_local State36 cache36;
bool eligible36(const ggml_tensor *w){
    const char *m=getenv("MODEL20");
    if(!m || strncmp(w->name,"blk.",4))return false;
    for(const char *key:{"lfm25","lfm3","q08","q25","k4","k5"})if(!strcmp(m,key))return true;
    return false;
}
const void *layout36(const ggml_tensor *w,bool capture,int width,cudaStream_t st){
    auto &c=cache36;
    auto it=c.table.find(w->data);
    if(it!=c.table.end())return it->second;
    if(capture)return nullptr;
    if(width==0){
        c.table.emplace(w->data,w->data);
        ++c.direct;
        return w->data;
    }
    size_t avail,total;
    const int blocks=int(w->ne[0]/256*w->ne[1]);
    size_t bytes=width<0 ? ggml_nbytes(w)+4ull*blocks : size_t(width)*blocks;
    CUDA_CHECK(cudaMemGetInfo(&avail,&total));
    void *p=nullptr;
    // Leave space for the existing output head, recurrent states and desktop.
    if(avail>bytes+(1024ull<<20)){
        auto err=cudaMalloc(&p,bytes);
        if(err==cudaErrorMemoryAllocation){cudaGetLastError();p=nullptr;}
        else CUDA_CHECK(err);
    }
    if(p){
        if(w->type==GGML_TYPE_Q5_K)k36::prepare<true>(w->data,p,blocks,width,st);
        else k36::prepare<false>(w->data,p,blocks,width,st);
        c.bytes+=bytes;
    }else ++c.skips;
    c.table.emplace(w->data,p);
    return p;
}
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    const int n=x->ne[1];
    const bool five=w->type==GGML_TYPE_Q5_K;
    if((!five && w->type!=GGML_TYPE_Q4_K) || ids || f || n!=1 || y->ne[1]!=n ||
       ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 || !w->data || (uintptr_t)w->data%16 ||
       x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
       !ggml_is_matrix(y) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
       w->ne[0]!=x->ne[0] || w->ne[1]!=y->ne[0] || !w->buffer ||
       ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !eligible36(w))
        return ref(ctx,w,x,ids,y,f);
    int k=w->ne[0],rows=w->ne[1],pad=GGML_PAD(k,MATRIX_ROW_PADDING),pitch=pad/32;
    const auto plan=k36::plan(five,k,rows);
    if(!plan.run)return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(st,&status));
    const bool capture=status!=cudaStreamCaptureStatusNone;
    const void *packed=layout36(w,capture,plan.bytes,st);
    if(!packed)return ref(ctx,w,x,ids,y,f);
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc(n*pitch*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,n,1,1,st);
        act=tmp.get();
    }
    auto a=(const block_q8_1*)act;
    auto out=(float*)y->data;
    ++cache36.calls[five];
    plan.run(w->data,packed,a,out,rows,st);
    CUDA_CHECK(cudaGetLastError());
    if(getenv("TRACE20") && !capture && cache36.checked.insert(w->data).second){
        const int count=rows*n;
        ggml_cuda_pool_alloc<float> reference(ctx.pool(),count);
        ggml_cuda_op_mul_mat_vec_q(ctx,w,x,y,(const char*)w->data,nullptr,(const char*)a,
            reference.get(),0,rows,n,pad,st);
        std::vector<float> lhs(count),rhs(count);
        size_t bytes=count*sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(lhs.data(),out,bytes,cudaMemcpyDeviceToHost,st));
        CUDA_CHECK(cudaMemcpyAsync(rhs.data(),reference.get(),bytes,cudaMemcpyDeviceToHost,st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if(memcmp(lhs.data(),rhs.data(),bytes))GGML_ABORT("P36 mismatch %s n=%d",w->name,n);
        for(float f:lhs)if(!std::isfinite(f))GGML_ABORT("P36 nonfinite");
        cache36.floats+=count;
    }
}
