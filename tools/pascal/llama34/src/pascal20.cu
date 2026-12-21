#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "stripe.cuh"
#include "head20.cuh"
#include "q8.cuh"
#include <dlfcn.h>
#include <unordered_map>
#include <cstring>
#include <cstdio>
#include <cstdlib>

// For a single fixed model per process, one GPU, no reloads or adapters.
// Never modify the source tensor. Prefill and unsupported shapes stay native.
struct Copies {
    std::unordered_map<const void*,void*> table;
    long q4=0,q6=0,q8=0,bytes=0,skips=0;
    ~Copies(){
        fprintf(stderr,"P20 calls q4=%ld q6=%ld q8=%ld copies=%zu bytes=%ld skips=%ld\n",q4,q6,q8,table.size(),bytes,skips);
    }
};
static thread_local Copies cache;
template<int K> static void stripe(void *dst,int rows,cudaStream_t stream){
    stripe14<K,false><<<rows/4,256,0,stream>>>((uint4*)dst);
}
template<int K> static void mat(const void *w,int rows,const block_q8_1 *x,int pitch,float*y,cudaStream_t st) {
    constexpr int G=K>=192?1:2;
    mat14<K,1,G,2,true><<<rows/(4*G),dim3(32,2*G),0,st>>>((const unsigned char*)w,x,pitch,y,rows);
}
#define KEYS(F) F(48) F(64) F(80) F(128) F(192) F(288) F(384)
static void *copy20(const ggml_tensor *w,cudaStream_t st){
    auto it=cache.table.find(w->data);
    if(it!=cache.table.end())return it->second;
    void *p=nullptr;
    auto bytes=ggml_nbytes(w);
    size_t free,total;
    CUDA_CHECK(cudaMemGetInfo(&free,&total));
    if(free<bytes+(!strcmp(getenv("MODE20"),"new")?320:512)*1024*1024){
        cache.table.emplace(w->data,nullptr);++cache.skips;
        return nullptr;
    }
    CUDA_CHECK(cudaMalloc(&p,bytes));
    int rows=w->ne[1];
    if(w->type==GGML_TYPE_Q8_0){
        store8<<<(rows*48+255)/256,256,0,st>>>((const block_q8_0*)w->data,(unsigned char*)p,rows);
    }else{
        CUDA_CHECK(cudaMemcpyAsync(p,w->data,bytes,cudaMemcpyDeviceToDevice,st));
        if(w->type==GGML_TYPE_Q6_K)plane_layout(p,rows,false,st);
        else switch(w->ne[0]/32){
#define PACK(K) case K:stripe<K>(p,rows,st);break;
            KEYS(PACK)
#undef PACK
            default:abort();
        }
    }
    CUDA_CHECK(cudaGetLastError());
    cache.table.emplace(w->data,p);
    cache.bytes+=bytes;
    return p;
}
static bool selected(const ggml_tensor *w) {
    const auto k=w->ne[0],r=w->ne[1];
    const bool q=!strcmp(getenv("MODEL20"),"q4");
    if(!strcmp(w->name,"token_embd.weight")){
        return q?(w->type==GGML_TYPE_Q6_K && k==2560 && r==248320):
                 (w->type==GGML_TYPE_Q8_0 && k==1536 && r==262144);
    }
    if(w->type!=GGML_TYPE_Q4_0||strncmp(w->name,"blk.",4)!=0||r%8)return false;
    if(q)return (k==2560&&(r==1024||r==4096||r==8192||r==9216))||((k==4096||k==9216)&&r==2560);
    return (k==1536&&(r==256||r==512||r==2048||r==4096||r==6144||r==12288))||
           ((k==2048||k==4096||k==6144||k==12288)&&r==1536);
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    bool ok=!ids&&!f&&x->ne[1]==1&&y->ne[1]==1&&x->type==GGML_TYPE_F32&&y->type==GGML_TYPE_F32&&
        ggml_is_matrix(w)&&ggml_is_matrix(x)&&ggml_is_matrix(y)&&ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&
        ggml_is_contiguous(y)&&w->ne[0]==x->ne[0]&&w->ne[1]==y->ne[0]&&
        ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS&&selected(w);
    auto st=ctx.stream();
    void *packed=ok?copy20(w,st):nullptr;
    if(!packed){ref(ctx,w,x,ids,y,f);return;}
    int k=w->ne[0],rows=w->ne[1],pad=GGML_PAD(k,MATRIX_ROW_PADDING),pitch=pad/32;
    const void *act=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!act){
        tmp.alloc(pitch*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,pad,1,1,1,st);
        act=tmp.get();
    }
    auto a=(const block_q8_1*)act;
    auto out=(float*)y->data;
    if(w->type==GGML_TYPE_Q6_K){
        ++cache.q6;
        head20<1,2,2,true,true><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)packed,a,pitch,out);
    }else if(w->type==GGML_TYPE_Q8_0){
        ++cache.q8;
        head8<4><<<rows/4,dim3(32,8),0,st>>>((const unsigned char*)packed,a,out,rows);
    }else{
        ++cache.q4;
        switch(k/32){
#define RUN(K) case K:mat<K>(packed,rows,a,pitch,out,st);break;
            KEYS(RUN)
#undef RUN
            default:abort();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
