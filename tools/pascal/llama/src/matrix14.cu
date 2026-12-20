#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "stripe.cuh"
#include "tiles.cuh"
#include "fattn.cuh"
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
bool packed(void*);
static long counts[3],head,split;
struct Monitor14{
    ~Monitor14(){fprintf(stderr,"P14 q4=%ld,%ld,%ld q6=%ld split_attention=%ld\n",counts[0],counts[1],counts[2],head,split);}
} monitor14;
int selected(int type,int k,int n){
    if(type==2 && ((k==3584 && (n==3584||n==512||n==18944)) || (k==18944 && n==3584)))return 1;
    if(type==14 && k==3584 && n==152064)return 2;
    return 0;
}
void layout14(int type,void* w,int blocks,int k,bool back,cudaStream_t st){
    if(type==14){permute(14,w,blocks,back,st);return;}
    if(blocks%(4*(k/32)) || (uintptr_t)w%16)abort();
#define STRIPE(K) if(back)stripe14<K,true><<<blocks/(4*K),256,0,st>>>((uint4*)w);else stripe14<K,false><<<blocks/(4*K),256,0,st>>>((uint4*)w)
    if(k==3584){STRIPE(112);}else if(k==18944){STRIPE(592);}else abort();
#undef STRIPE
    CUDA_CHECK(cudaGetLastError());
}
// Keep the head's original lane assignment, DP4A correction and FP32 ordering.
template<int N> __global__ void logits14(const void *w,const block_q8_1 *x,int pitch,float *y){
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=blockIdx.x*2+g;
    float sum[N][2]={};
    #pragma unroll 2
    for(int k=lane/16+2*part;k<14;k+=4){
        #pragma unroll
        for(int t=0;t<N;t++)for(int r=0;r<2;r++)
            sum[t][r]+=dot6<14>(w,x+t*pitch+8*k,((row*2)+r)*14+k,lane%16);
    }
    __shared__ float buf[2][N][2][32];
    if(part)for(int t=0;t<N;t++)for(int r=0;r<2;r++)buf[g][t][r][lane]=sum[t][r];
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int t=0;t<N;t++)for(int r=0;r<2;r++){
        float f=warp_reduce_sum<32,true>(sum[t][r]+buf[g][t][r][lane]);
        if(!lane)y[t*152064+2*row+r]=f;
    }
}
template<int N> void launch14(int k,int rows,const void *w,const block_q8_1 *x,int pitch,float *y,cudaStream_t st){
    if(rows==152064){logits14<N><<<rows/4,dim3(32,4),0,st>>>(w,x,pitch,y);head++;return;}
    counts[N-1]++;
    if(k==3584)mat14<112,N,2,2,true><<<rows/8,dim3(32,4),0,st>>>((const unsigned char*)w,x,pitch,y,rows);
    else mat14<592,N,1,2,true><<<rows/4,dim3(32,2),0,st>>>((const unsigned char*)w,x,pitch,y,rows);
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    if(!packed(w->data)){ref(ctx,w,x,ids,y,f);return;}
    int k=w->ne[0],rows=w->ne[1],n=x->ne[1];
    if(!selected(w->type,k,rows)||ids||f||!ggml_is_matrix(w)||!ggml_is_matrix(x)||!ggml_is_matrix(y)||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(y)||
       y->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||x->ne[0]!=k||y->ne[0]!=rows||y->ne[1]!=n||n<1||n>3)abort();
    auto st=ctx.stream();
    int pad=GGML_PAD(k,MATRIX_ROW_PADDING),pitch=pad/32;
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc(n*pitch*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,n,1,1,st);
        act=tmp.get();
    }
#define LAUNCH(N) case N:launch14<N>(k,rows,w->data,(const block_q8_1*)act,pitch,(float*)y->data,st);break
    switch(n){LAUNCH(1);LAUNCH(2);LAUNCH(3);default:abort();}
#undef LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
// Only the experimental micro predictor batches queries. Use the vendor
// single-query operation for each position, preserving its own causal mask.
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_flash_attn_ext)>(dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor"));
    if(!ref)abort();
    auto q=dst->src[0],m=dst->src[3];
    if(!getenv("MICRO14")||q->ne[1]<2||q->ne[1]>3||!m||q->ne[3]!=1||q->ne[2]!=28||dst->ne[2]!=q->ne[1]){
        ref(ctx,dst);return;
    }
    split++;
    for(int t=0;t<q->ne[1];t++){
        ggml_tensor a=*q,mask=*m,b=*dst;
        a.data=(char*)q->data+t*q->nb[1];a.ne[1]=1;
        mask.data=(char*)m->data+t*m->nb[1];mask.ne[1]=1;
        b.data=(char*)dst->data+t*dst->nb[2];b.ne[2]=1;
        b.src[0]=&a;b.src[3]=&mask;
        ref(ctx,&b);
    }
}
