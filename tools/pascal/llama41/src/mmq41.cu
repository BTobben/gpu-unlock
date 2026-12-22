#include "tiles41/mmq.cuh"
#include "quantize.cuh"
#include <dlfcn.h>
#include <cstring>
#include <cstdio>
#include <vector>
#include <set>
#include <tuple>
#include <algorithm>
#ifndef TUNE41
#include "tiles41plan.h"
#endif
namespace {
struct Audit {
    int calls=0,checked=0;
    std::set<std::tuple<int,int,int>> seen;
    ~Audit(){fprintf(stderr,"P41 mmq=%d verified=%d\n",calls,checked);}
};
thread_local Audit stats;
template<int J> void launch41(ggml_backend_cuda_context &ctx,mmq_args args,cudaStream_t st){
    args.ntj=(args.ncols_dst+J-1)/J;
    args.J_best=J;
    launch_mul_mat_q_impl<GGML_TYPE_Q4_0,J,false,GGML_PREC_Q8,false>(ctx,args,st);
}
}
void ggml_cuda_mul_mat_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=(decltype(&ggml_cuda_mul_mat_q))dlsym(RTLD_NEXT,"_Z19ggml_cuda_mul_mat_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
    if(!ref)abort();
    int k=w->ne[0],r=w->ne[1],n=x->ne[1];
    if((n!=49 && n!=51) || w->type!=GGML_TYPE_Q4_0 || ids || f || ctx.device!=0 ||
       ggml_cuda_info().devices[0].cc!=610 || x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
       !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_contiguous(w) ||
       !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || x->ne[0]!=k || y->ne[0]!=r || y->ne[1]!=n ||
       r%128 || k%512 || !w->buffer || ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
       strncmp(w->name,"blk.",4))return ref(ctx,w,x,ids,y,f);
#ifdef TUNE41
    if(!stats.seen.emplace(k,r,n).second)return ref(ctx,w,x,ids,y,f);
    int tile=64;
#else
    int tile=tile41(k,r,n);
    if(tile==64)return ref(ctx,w,x,ids,y,f);
#endif
    auto st=ctx.stream();
    const int stride=n*k/32*sizeof(block_q8_1)/4;
    ggml_cuda_pool_alloc<int> packed(ctx.pool(),stride+2560);
    quantize_mmq_q8_1_cuda(x->data,x->type,nullptr,packed.get(),w->type,k,k,k*n,k*n,k,n,1,1,st);
    mmq_args args={(const char*)w->data,w->type,packed.get(),nullptr,nullptr,y->data,y->type,nullptr,
        k,r,n,k/32,n,r,1,1,r*k/32,stride,r*n,1,1,r*k/32,stride,r*n,1,64,{}};
    auto go=[&](int j){
        if(j==56)launch41<56>(ctx,args,st);
        else if(j==32)launch41<32>(ctx,args,st);
        else launch41<64>(ctx,args,st);
    };
    ++stats.calls;
    go(tile);
    auto output=[&](){
        std::vector<float> v(n*r);
        CUDA_CHECK(cudaMemcpyAsync(v.data(),y->data,v.size()*4,cudaMemcpyDeviceToHost,st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for(auto z:v)if(!std::isfinite(z))GGML_ABORT("MMQ nonfinite");
        return v;
    };
#ifdef TUNE41
    auto base=output();
    for(int j:{32,56}){
        go(j);auto b=output();
        if(memcmp(b.data(),base.data(),n*r*4))GGML_ABORT("MMQ parity");
        ++stats.checked;
    }
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
    int js[]={32,56,64};
    for(int i=0;i<15;i++)for(int l=0;l<3;l++){
        int j=js[(i+l)%3];
        CUDA_CHECK(cudaEventRecord(a,st));for(int m=0;m<8;m++)go(j);
        CUDA_CHECK(cudaEventRecord(b,st));CUDA_CHECK(cudaEventSynchronize(b));
        float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
        fprintf(stderr,"P41 tile %d %d %d %d %d %.5f\n",k,r,n,j,i,125*ms);
    }
    cudaEventDestroy(a);cudaEventDestroy(b);
#else
    if(getenv("TRACE20") && stats.seen.emplace(k,r,n).second){
        auto a=output();go(64);auto b=output();
        if(memcmp(a.data(),b.data(),n*r*4))GGML_ABORT("P41 MMQ mismatch");
        ++stats.checked;
    }
#endif
}
