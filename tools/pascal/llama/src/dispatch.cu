// Qwen2.5 7B b13525. The unselected path stays inside the release library.
#include "mmvq.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "columns13.cuh"
#include "flat.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

bool launch_k(int,int,int,int,const void*,const void*,float*,const float*,cudaStream_t);

struct Table {
    struct Choice {int type,k,n,mode;};
    Choice rows[32]; int size=0;
    long calls=0,hits=0;

    Table() {
        const char *path=getenv("PASCAL_TABLE");
        if (!path) return;
        FILE *in=fopen(path,"r");
        if (!in) {perror(path);exit(2);}
        while(size<32) {
            auto &r=rows[size];
            if (fscanf(in,"%d%d%d%d",&r.type,&r.k,&r.n,&r.mode)!=4) break;
            ++size;
        }
        fclose(in);
    }
    ~Table(){fprintf(stderr,"P6 calls=%ld hits=%ld\n",calls,hits);}
} static tab;

bool packed(void*);
int selected(int type,int k,int n) {
    if(getenv("PASCAL_PACK13")){
        if(type==2 && ((k==896 && (n==4864 || n==896 || n==128)) || (k==4864 && n==896)))return 12;
        if(type==8 && k==896 && n==151936)return 13;
    }
    for(int i=0;i<tab.size;i++) {
        const auto &r=tab.rows[i];
        if(r.type==type && r.k==k && r.n==n) return r.mode;
    }
    return 0;
}
#include <random>
#include <algorithm>
#include <vector>
#include <cmath>
void launch8(int,int,int,int,const void*,const void*,const void*,int,float*,cudaStream_t);
struct Profile8 {
    int fuse=getenv("PASCAL_FUSE")?atoi(getenv("PASCAL_FUSE")):1;
    int head=getenv("PASCAL_HEAD")?atoi(getenv("PASCAL_HEAD")):0;
    bool joint=getenv("PASCAL_COLUMNS13")!=nullptr;
    long joined[3]={};
    long gates=0,bias=0,heads=0,multi=0;
    ~Profile8(){fprintf(stderr,"P13 columns2=%ld columns3=%ld columns4=%ld\n",joined[0],joined[1],joined[2]);fprintf(stderr,"P8 fusion=%d head=%d gates=%ld bias=%ld heads=%ld multi=%ld\n",fuse,head,gates,bias,heads,multi);}
} static cfg;
// Only opt into llama.cpp's existing graph matching and alias checks for
// matrices handled by this specialization. Keep other devices/ops untouched.
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor *t){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_should_fuse_mul_mat_vec_q)>(
        dlsym(RTLD_NEXT,"_Z35ggml_cuda_should_fuse_mul_mat_vec_qPK11ggml_tensor"));
    if(!ref)abort();
    if(t->op==GGML_OP_MUL_MAT && t->src[0] && (t->src[0]->ne[0]==896||t->src[0]->ne[0]==4864) && packed(t->src[0]->data))return false;
    if(cfg.fuse&&t->op==GGML_OP_MUL_MAT&&t->ne[1]==1&&t->ne[2]==1&&t->ne[3]==1&&
       t->src[0]->type==GGML_TYPE_Q4_0 && t->src[1]->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&
       t->src[0]->ne[0]==3584&&ggml_is_contiguous(t->src[1])&&packed(t->src[0]->data)){
        if(t->ne[0]==18944 && cfg.fuse!=3)return true;
        if(t->ne[0]==512||t->ne[0]==3584)return true;
    }
    return ref(t);
}
#include "verify.cuh"
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f) {
    static auto standard=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!standard)abort();
    ++tab.calls;
    if(!packed(w->data)){standard(ctx,w,x,ids,y,f);return;}
    const int k=w->ne[0],rows=w->ne[1],n=x->ne[1],mode=selected(w->type,k,rows);
    if(!mode||ids||!ggml_is_matrix(w)||!ggml_is_matrix(x)||!ggml_is_matrix(y)||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(y)||
       y->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||x->ne[0]!=k||y->ne[0]!=rows||y->ne[1]!=n||
       n<1||n>4||(f&&(f->gate_bias||f->x_scale||f->gate_scale||f->shared_up)))abort();
    auto stream=ctx.stream();
    auto bias=f&&f->x_bias?(const float*)f->x_bias->data:nullptr;
    auto gate=f&&f->gate?f->gate->data:nullptr;
    if(bias&&(n!=1||f->x_bias->type!=GGML_TYPE_F32||!ggml_is_contiguous(f->x_bias)||ggml_nelements(f->x_bias)!=rows))abort();
    if(gate&&(!packed(gate)||n!=1||bias||f->glu_op!=GGML_GLU_OP_SWIGLU||mode<21||!ggml_are_same_shape(w,f->gate)))abort();
    int pad=GGML_PAD(k,MATRIX_ROW_PADDING),pitch=pad/32;
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc(n*pitch*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,n,1,1,stream);
        act=tmp.get();
    }
    auto dst=(float*)y->data;
    if(k==896||k==4864){
        if(gate||bias)abort();
        for(int t=0;t<n;t++){
            auto q=(const block_q8_1*)act+t*pitch;
            auto mat=(const unsigned char*)w->data;
            if(w->type==GGML_TYPE_Q8_0)flat<8,28,2,4,4><<<rows/8,dim3(32,4),0,stream>>>(mat,q,dst+t*rows,nullptr);
            else if(k==896)flat<2,28,1,2,1><<<rows/2,dim3(32,2),0,stream>>>(mat,q,dst+t*rows,nullptr);
            else flat<2,152,1,2,2><<<rows/2,dim3(32,2),0,stream>>>(mat,q,dst+t*rows,nullptr);
        }
    }else if(cfg.joint && n>1 && w->type==GGML_TYPE_Q4_0 && mode==13 && k==3584 && rows==512 && !bias && !gate){
        project13(n,w->data,act,pitch,dst,stream);
        cfg.joined[n-2]++;
    }else if(n>1&&(w->type==GGML_TYPE_Q6_K||mode>=21)){
        if(gate||bias)abort();
        verify9(ctx,n,k,rows,w->data,act,pitch,dst,stream);
    }else if(gate){
        launch8(cfg.fuse,k,rows,n,w->data,gate,act,pitch,dst,stream);cfg.gates++;
    }else if(w->type==GGML_TYPE_Q6_K && (cfg.head||n>1)){
        if(bias)abort();
        launch8(cfg.head,k,rows,n,w->data,nullptr,act,pitch,dst,stream);cfg.heads++;

    }else for(int t=0;t<n;t++){
        if(!launch_k(mode,w->type,k,rows,w->data,(const block_q8_1*)act+t*pitch,dst+t*rows,bias,stream))abort();
    }
    if(bias)cfg.bias++;
    if(n>1)cfg.multi++;
    CUDA_CHECK(cudaGetLastError());++tab.hits;
}
