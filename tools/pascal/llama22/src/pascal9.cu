// b13525, one fixed Qwen3.5-9B GGUF and one CUDA0 stream. No adapters.
// Only change GPU weight bytes between the first MMVQ use and the next
// graph change. Never pack the embedding, a host tensor or a shared view.
#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "stripe.cuh"
#include "head20.cuh"
#include <dlfcn.h>
#include <unordered_map>
#include <cstring>

struct Matrix9 {
    void *ptr;
    int k, rows;
    bool head;
    template<bool Back> void reorder(cudaStream_t st) const {
        auto p=static_cast<uint4*>(ptr);
        if(head)plane20<Back,64><<<rows/4,256,0,st>>>(p);
        else if(k==4096)stripe14<128,Back><<<rows/4,256,0,st>>>(p);
        else if(k==12288)stripe14<384,Back><<<rows/4,256,0,st>>>(p);
        else abort();
        CUDA_CHECK(cudaGetLastError());
    }
};
struct State9 {
    std::unordered_map<void*,Matrix9> live;
    uint64_t uid=0;
    const ggml_cgraph *graph=nullptr;
    cudaStream_t stream=nullptr;
    long packs=0,restores=0,heads=0,hits=0;
    bool inside=false;
    ~State9(){fprintf(stderr,"P21 device packs=%ld restores=%ld live=%zu q4=%ld q6=%ld\n",
                       packs,restores,live.size(),hits,heads);}
};
static thread_local State9 s9;
static bool decode9(ggml_cgraph *g) {
    if(g->n_nodes<500 || !g->uid)return false;
    int n=0;
    for(int i=0;i<g->n_nodes;i++){
        auto t=g->nodes[i];
        if(t->op!=GGML_OP_MUL_MAT || !t->src[0])continue;
        auto w=t->src[0];
        if((w->type==GGML_TYPE_Q4_0 && !strncmp(w->name,"blk.",4)) ||
            (w->type==GGML_TYPE_Q6_K && !strcmp(w->name,"output.weight"))){
            if(t->ne[1]!=1 || !ggml_is_matrix(t) || !ggml_is_contiguous(t))return false;
            n++;
        }
    }
    return n==173;
}
// This wrapper precedes graphs.so. The first call for a new uid is
// uncaptured. Packing inside a recorded graph would corrupt its next replay.
ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph *g){
    static auto run=(decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async");
    if(!run)abort();
    if(strcmp(ggml_backend_name(be),"CUDA0"))return run(be,g);
    auto st=static_cast<ggml_backend_cuda_context*>(be->context)->stream();
    auto &s=s9;
    if(s.graph!=g || s.uid!=g->uid || !s.uid){
        if(!s.live.empty()){
            if(st!=s.stream)abort();
            for(auto &e:s.live)e.second.reorder<true>(st);
            s.restores+=s.live.size();
            s.live.clear();
        }
        s.graph=g;s.stream=st;s.uid=decode9(g)?g->uid:0;
    }
    s.inside=s.uid!=0;
    auto status=run(be,g);
    if(s.inside && s.live.size()!=173){
        fprintf(stderr,"P21 unexpected packed count=%zu\n",s.live.size());abort();
    }
    s.inside=false;
    return status;
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    auto &s=s9;
    const int k=w->ne[0],rows=w->ne[1];
    const bool head=w->type==GGML_TYPE_Q6_K && !strcmp(w->name,"output.weight") && k==4096 && rows==248320;
    const bool q4=w->type==GGML_TYPE_Q4_0 && !strncmp(w->name,"blk.",4) &&
        ((k==4096 && (rows==1024||rows==4096||rows==8192||rows==12288)) || (k==12288 && rows==4096));
    if(!s.inside || (!head&&!q4)){
        if(s.live.count(w->data))abort();
        return ref(ctx,w,x,ids,y,f);
    }
    auto st=ctx.stream();
    if(ids||f||st!=s.stream||x->ne[1]!=1||y->ne[1]!=1||x->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||
       !ggml_is_matrix(w)||!ggml_is_matrix(x)||!ggml_is_matrix(y)||!ggml_is_contiguous(w)||!ggml_is_contiguous(x)||
       !ggml_is_contiguous(y)||k!=x->ne[0]||rows!=y->ne[0]||w->view_src||!w->buffer||ggml_backend_buffer_is_host(w->buffer)||
       ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS||uintptr_t(w->data)%16)abort();
    auto it=s.live.find(w->data);
    if(it==s.live.end()){
        cudaStreamCaptureStatus cap;
        CUDA_CHECK(cudaStreamIsCapturing(st,&cap));
        if(cap!=cudaStreamCaptureStatusNone)abort();
        Matrix9 m{w->data,k,rows,head};
        m.reorder<false>(st);
        s.live.emplace(w->data,m);++s.packs;
    }else if(it->second.k!=k||it->second.rows!=rows||it->second.head!=head)abort();
    auto a=(const block_q8_1*)ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!a){
        tmp.alloc(k/32*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,k,1,1,1,st);
        a=(const block_q8_1*)tmp.get();
    }
    auto out=(float*)y->data;
    if(head){
        ++s.heads;
        head20<1,2,2,true,true,16><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)w->data,a,k/32,out);
    }else{
        ++s.hits;
        auto p=(const unsigned char*)w->data;
        if(k==4096)mat14<128,1,2,2,true><<<rows/8,dim3(32,4),0,st>>>(p,a,128,out,rows);
        else mat14<384,1,1,2,true><<<rows/4,dim3(32,2),0,st>>>(p,a,384,out,rows);
    }
    CUDA_CHECK(cudaGetLastError());
}
