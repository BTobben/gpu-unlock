// Qwen2.5 7B b13525. The unselected path stays inside the release library.
#include "mmvq.cuh"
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
    long gates=0,bias=0,heads=0,multi=0;
    ~Profile8(){fprintf(stderr,"P8 fusion=%d head=%d gates=%ld bias=%ld heads=%ld multi=%ld\n",fuse,head,gates,bias,heads,multi);}
} static cfg;
// Only opt into llama.cpp's existing graph matching and alias checks for
// matrices handled by this specialization. Keep other devices/ops untouched.
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor *t){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_should_fuse_mul_mat_vec_q)>(
        dlsym(RTLD_NEXT,"_Z35ggml_cuda_should_fuse_mul_mat_vec_qPK11ggml_tensor"));
    if(!ref)abort();
    if(cfg.fuse&&t->op==GGML_OP_MUL_MAT&&t->ne[1]==1&&t->ne[2]==1&&t->ne[3]==1&&
       t->src[0]->type==GGML_TYPE_Q4_0 && t->src[1]->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&
       t->src[0]->ne[0]==3584&&ggml_is_contiguous(t->src[1])&&packed(t->src[0]->data)){
        if(t->ne[0]==18944 && cfg.fuse!=3)return true;
        if(t->ne[0]==512||t->ne[0]==3584)return true;
    }
    return ref(t);
}
static void tune_head(const void *w,const void*x,int pitch,float *y,cudaStream_t stream){
    const char *path=getenv("PASCAL_TUNE");
    static bool done=false;
    if(!path||done)return;
    done=true;
    FILE *f=fopen(path,"w");if(!f)abort();
    fprintf(f,"trial,mode,us,bit_equal,max_abs\n");
    std::vector<float> base(152064),test(152064);
    auto run=[&](int m){
        if(!m){if(!launch_k(14,14,3584,152064,w,x,y,nullptr,stream))abort();}
        else launch8(m,3584,152064,1,w,nullptr,x,pitch,y,stream);
    };
    run(0);CUDA_CHECK(cudaMemcpyAsync(base.data(),y,base.size()*4,cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
    std::vector<int> modes{0,1,2,3,4,5,6,7,8};std::mt19937 rng(8107);
    for(int trial=-1;trial<11;trial++){
        std::shuffle(modes.begin(),modes.end(),rng);
        for(int m:modes){
            CUDA_CHECK(cudaEventRecord(a,stream));
            for(int j=0;j<3;j++)run(m);
            CUDA_CHECK(cudaEventRecord(b,stream));
            CUDA_CHECK(cudaMemcpyAsync(test.data(),y,test.size()*4,cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));float mx=0;
            for(int j=0;j<152064;j++){if(!std::isfinite(test[j]))abort();mx=fmaxf(mx,fabsf(test[j]-base[j]));}
            if(trial>=0)fprintf(f,"%d,%d,%.5f,%d,%.9g\n",trial,m,ms*1000/3,!memcmp(test.data(),base.data(),152064*4),mx);
        }
    }
    CUDA_CHECK(cudaEventDestroy(a));CUDA_CHECK(cudaEventDestroy(b));fclose(f);
}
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
    if(w->type==GGML_TYPE_Q6_K&&n==1)tune_head(w->data,act,pitch,dst,stream);
    if(gate){
        launch8(cfg.fuse,k,rows,n,w->data,gate,act,pitch,dst,stream);cfg.gates++;
    }else if(w->type==GGML_TYPE_Q6_K && (cfg.head||n>1)){
        if(bias)abort();
        launch8(cfg.head,k,rows,n,w->data,nullptr,act,pitch,dst,stream);cfg.heads++;
    }else if(n>1&&mode>=21){
        launch8(0,k,rows,n,w->data,nullptr,act,pitch,dst,stream);
    }else for(int t=0;t<n;t++){
        if(!launch_k(mode,w->type,k,rows,w->data,(const block_q8_1*)act+t*pitch,dst+t*rows,bias,stream))abort();
    }
    if(bias)cfg.bias++;
    if(n>1)cfg.multi++;
    CUDA_CHECK(cudaGetLastError());++tab.hits;
}
