// Laboratory only. Multi-token evaluation must pass a full-model serial
// comparison before it can ever be used in the launcher.
#include "head43.cuh"
#define PASCAL_MMVQ_INCLUDED
#include "direct39.cuh"
#include "fusion.cuh"
#include <dlfcn.h>
#include <cstring>
#include <cstdio>
namespace {
template<int K,int C,int M>
__global__ void columns(const block_q4_0 *__restrict__ wt,const block_q8_1 *__restrict__ x,float *out,int rows){
    int lane=threadIdx.x, row=blockIdx.x*4+threadIdx.y,i=2*(lane&1);
    float sum[2][C]={};
    #pragma unroll 1
    for(int j=0;j<K;j+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            int b=j+p*16+lane/2;
            if(b>=K)continue;
            float scale;
            uint2 w=d39::read39<M>(wt[row*K+b],lane,scale);
            int pair[]={int(w.x),int(w.y)};
            #pragma unroll
            for(int c=0;c<C;c++){
                const auto &q=x[c*K+b];
                int z[]={get_int_b4(q.qs,i),get_int_b4(q.qs,i+4),get_int_b4(q.qs,i+1),get_int_b4(q.qs,i+5)};
                sum[p][c]+=vec_dot_q4_0_q8_1_impl<2>(pair,z,scale,q.ds);
            }
        }
    }
    #pragma unroll
    for(int c=0;c<C;c++){
        float f=warp_reduce_sum<32,true>(sum[0][c]+sum[1][c]);
        if(!lane)out[c*rows+row]=f;
    }
}
template<int C> void launch(const ggml_tensor *w,const block_q8_1 *a,float *out,cudaStream_t st){
    int r=w->ne[1];
    if(w->type==GGML_TYPE_Q6_K)return h43::run<C,4,1,false>(w->data,a,out,r,st);
    auto src=(const block_q4_0*)w->data;
    if(w->ne[0]==2560)columns<80,C,4><<<r/4,dim3(32,4),0,st>>>(src,a,out,r);
    else if(w->ne[0]==4096)columns<128,C,9><<<r/4,dim3(32,4),0,st>>>(src,a,out,r);
    else columns<288,C,9><<<r/4,dim3(32,4),0,st>>>(src,a,out,r);
}
int enabled=0;
long hits[3]={};
}
extern "C" void joint43_set(int mode){enabled=mode;hits[0]=hits[1]=hits[2]=0;}
extern "C" long joint43_calls(int head){return hits[head];}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    int c=x->ne[1],k=w->ne[0],r=w->ne[1];
    bool head=w->type==GGML_TYPE_Q6_K && k==2560 && r==248320 &&
        (!strcmp(w->name,"token_embd.weight") || !strcmp(w->name,"output.weight"));
    bool blk=w->type==GGML_TYPE_Q4_0 && (k==2560 || k==4096 || k==9216) && !(r%4) && !strncmp(w->name,"blk.",4);
    bool other=enabled==2 && (w->type==GGML_TYPE_Q4_1 || w->type==GGML_TYPE_Q5_K ||
        w->type==GGML_TYPE_Q8_0) && !strncmp(w->name,"blk.",4) && k%MATRIX_ROW_PADDING==0;
    if(!enabled || !(head || blk || other) || ids || f || (c!=2 && c!=4) || y->ne[1]!=c ||
       ctx.device!=0 || ggml_cuda_info().devices[0].cc!=610 || !w->data || (uintptr_t)w->data%16 ||
       x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || !ggml_is_matrix(w) ||
       !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_contiguous(w) ||
       !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || k!=x->ne[0] || r!=y->ne[0] ||
       !w->buffer || ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc(c*(k/32)*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,k,c,1,1,st);
        act=tmp.get();
    }
    if(other){
        for(int i=0;i<c;i++)
            ggml_cuda_op_mul_mat_vec_q(ctx,w,x,y,(const char*)w->data,nullptr,
                (const char*)((const block_q8_1*)act+i*k/32),(float*)y->data+i*r,0,r,1,k,st);
        ++hits[2];
        return;
    }
    ++hits[head];
    (c==2?launch<2>:launch<4>)(w,(const block_q8_1*)act,(float*)y->data,st);
    CUDA_CHECK(cudaGetLastError());
}
