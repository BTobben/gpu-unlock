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
    const char *profile=getenv("P4_PROFILE");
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
    ~Table(){fprintf(stderr,"P4 calls=%ld hits=%ld\n",calls,hits);}
} static tab;

// Time one complete sequence of 197 matrix-vector calls per token.
// Drain events only between tokens, outside all timed pairs.
struct Profile {
    struct Entry {cudaEvent_t a,b; char name[96]; int q,k,n,m;size_t bytes;};
    Entry e[197];
    FILE *f;
    Profile() {
        f=fopen(tab.profile,"w"); if (!f || !getenv("GGML_CUDA_DISABLE_GRAPHS")) abort();
        fprintf(f,"token,tensor,type,k,rows,bytes,mode,us\n");
        for (auto &v:e) {CUDA_CHECK(cudaEventCreate(&v.a));CUDA_CHECK(cudaEventCreate(&v.b));}
    }
    void flush(int token) {
        CUDA_CHECK(cudaEventSynchronize(e[196].b));
        for(auto &v:e) {
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,v.a,v.b));
            fprintf(f,"%d,%s,%d,%d,%d,%zu,%d,%.5f\n",token,v.name,v.q,v.k,v.n,v.bytes,v.m,1000.*ms);
        }
        fflush(f);
    }
};
static Profile *pr=nullptr;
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
    Profile::Entry *v=nullptr;
    if (tab.profile && call>=197*5 && call<197*45) {
        if(!pr)pr=new Profile();
        v=pr->e+call%197;
        snprintf(v->name,sizeof v->name,"%s",w->name);
        v->q=w->type;v->k=k;v->n=n;v->m=mode;v->bytes=ggml_nbytes(w);
        CUDA_CHECK(cudaEventRecord(v->a,stream));
    }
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
    if(v) {
        CUDA_CHECK(cudaEventRecord(v->b,stream));
        if (call%197==196) pr->flush(call/197);
    }
}
