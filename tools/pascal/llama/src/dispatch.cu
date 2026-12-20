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
    ~Table(){fprintf(stderr,"P5 calls=%ld hits=%ld\n",calls,hits);}
} static tab;

bool packed(void*);
int selected(int type,int k,int n) {
    for(int i=0;i<tab.size;i++) {
        const auto &r=tab.rows[i];
        if(r.type==type && r.k==k && r.n==n) return r.mode;
    }
    return 0;
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f) {
    static auto standard=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if (!standard) abort();
    auto stream=ctx.stream();
    long call=tab.calls++;
    int k=w->ne[0],n=w->ne[1],mode=0;
    if (tab.size && !ids && ggml_is_vector(x) && ggml_is_matrix(w) && ggml_is_vector(y)
            && ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y)
            && y->type==GGML_TYPE_F32 && x->type==GGML_TYPE_F32 && x->ne[0]==k && y->ne[0]==n
            && (!f || (!f->gate && !f->shared_up && !f->gate_bias && !f->x_scale && !f->gate_scale
                    && (!f->x_bias || (f->x_bias->type==GGML_TYPE_F32 && ggml_is_contiguous(f->x_bias)
                            && ggml_nelements(f->x_bias)==n))))
            && ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        for(int i=0;i<tab.size;i++) {
            auto &r=tab.rows[i];
            if (r.type==w->type && r.k==k && r.n==n) {mode=r.mode;break;}
        }
    }
    if(!packed(w->data))mode=0;
    else if(!mode){fprintf(stderr,"Unexpected packed operation %s\n",w->name);abort();}
    if (!mode) standard(ctx,w,x,ids,y,f);
    else {
        const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
        ggml_cuda_pool_alloc<char> tmp(ctx.pool());
        if (!act) {
            int pad=GGML_PAD(k,MATRIX_ROW_PADDING);
            tmp.alloc(pad/32*sizeof(block_q8_1));
            quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,1,1,1,stream);
            act=tmp.get();
        }
        auto bias=f && f->x_bias?(const float *)f->x_bias->data:nullptr;
        if(!launch_k(mode,w->type,k,n,w->data,act,(float*)y->data,bias,stream))abort();
        CUDA_CHECK(cudaGetLastError());
        ++tab.hits;
    }
}
