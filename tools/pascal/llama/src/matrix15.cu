#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "stripe.cuh"
#include "head15.cuh"
#include "variants18.cuh"
#include "draft18.cuh"
bool dispatch15(ggml_backend_cuda_context&,ggml_tensor*);
#include "fattn.cuh"
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
bool packed(void*);
static long proposals18[2];
static long counts[3],head,split,att[3];
struct Monitor14{
    ~Monitor14(){fprintf(stderr,"P18 proposal_q4=%ld,%ld\n",proposals18[0],proposals18[1]);fprintf(stderr,"P15 q4=%ld,%ld,%ld shared_head=%ld split=%ld grouped=%ld,%ld,%ld\n",counts[0],counts[1],counts[2],head,split,att[0],att[1],att[2]);}
} monitor14;
int selected(int type,int k,int n){
    if(type==2 && ((k==3584 && (n==3584||n==512||n==18944)) || (k==18944 && n==3584)))return 1;
    if(type==14 && k==3584 && n==152064)return 2;
    return 0;
}
void layout14(int type,void* w,int blocks,int k,bool back,cudaStream_t st){
    if(type==14){
        if(k!=3584 || blocks!=152064*14)abort();
        plane_layout(w,152064,back,st);
        return;
    }
    if(type!=2)abort();
    if(blocks%(4*(k/32)) || (uintptr_t)w%16)abort();
#define STRIPE(K) if(back)stripe14<K,true><<<blocks/(4*K),256,0,st>>>((uint4*)w);else stripe14<K,false><<<blocks/(4*K),256,0,st>>>((uint4*)w)
    if(k==3584){STRIPE(112);}else if(k==18944){STRIPE(592);}else abort();
#undef STRIPE
    CUDA_CHECK(cudaGetLastError());
}
template<int N> void launch14(int k,int rows,const void *w,const block_q8_1 *x,int pitch,float *y,cudaStream_t st){
    if(rows==152064){
        vocab18<N>(N==3?4:6,rows,w,x,pitch,y,st);head++;return;
    }
    counts[N-1]++;
    // Keep the streaming path on shapes where the cache tests were tied.
    if(k==3584){
        constexpr int common=N==1?7:8;
        int choice=rows==512?(N==3?3:0):(rows==18944?common:0);
        matrix18<112,N>(choice,rows,w,x,pitch,y,st);
    }else matrix18<592,N>(N==2?8:0,rows,w,x,pitch,y,st);
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    bool small=getenv("PASCAL_SMALL18") && w->type==GGML_TYPE_Q4_0 && !ids && !f &&
        ((w->ne[0]==896 && (w->ne[1]==896||w->ne[1]==128||w->ne[1]==4864||w->ne[1]==151936)) ||
         (w->ne[0]==4864 && w->ne[1]==896)) && x->ne[1]>=1 && x->ne[1]<=2 &&
         ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(y) &&
         ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
         x->type==GGML_TYPE_F32 && y->type==GGML_TYPE_F32;
    if(!small&&!packed(w->data)){ref(ctx,w,x,ids,y,f);return;}
    int k=w->ne[0],rows=w->ne[1],n=x->ne[1];
    if((!small&&!selected(w->type,k,rows))||ids||f||!ggml_is_matrix(w)||!ggml_is_matrix(x)||!ggml_is_matrix(y)||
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
    if(small){
        proposals18[n-1]++;
#define D18(K,N) proposal18<K,N,4><<<rows/4,dim3(32,4),0,st>>>((const block_q4_0*)w->data,(const block_q8_1*)act,pitch,(float*)y->data,rows)
        if(k==896){if(n==1)D18(28,1);else D18(28,2);}
        else {if(n==1)D18(152,1);else D18(152,2);}
#undef D18
        CUDA_CHECK(cudaGetLastError());return;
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
    if(getenv("PASCAL_ATT15") && (q->ne[1]==1 || (getenv("MICRO14") && q->ne[1]<=3))
       && dispatch15(ctx,dst)){att[q->ne[1]-1]++;return;}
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
