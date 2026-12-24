// Compare raw attention tensors and interleaved CUDA event timings before API tests.
#include "launch42.cuh"
#include "fattn.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include <random>
#include <vector>
#include <algorithm>
#include <cstdio>
namespace {
using Fn=void(*)(ggml_backend_cuda_context&,ggml_tensor*);
template<int D> void run(ggml_backend_cuda_context &ctx,int len,int gap){
    constexpr int n=1,H=D==128?28:16;
    ggml_tensor q{},k{},v{},m{},dst{};
    std::mt19937 rng(61+gap+len);
    auto alloc=[&](ggml_tensor &x,int d,int n,int h,ggml_type type,bool heads){
        x.type=type;
        x.ne[0]=d;x.ne[1]=n;x.ne[2]=h;x.ne[3]=1;
        x.nb[0]=ggml_type_size(type);
        x.nb[1]=x.nb[0]*d*(heads?h:1);
        x.nb[2]=x.nb[0]*d*(heads?1:n);
        x.nb[3]=x.nb[0]*d*n*h;
        CUDA_CHECK(cudaMalloc(&x.data,x.nb[3]));
        if(&x==&dst)return;
        if(type==GGML_TYPE_F16){
            std::vector<half> a(d*n*h);
            for(size_t i=0;i<a.size();i++)a[i]=(&x==&m ? (int(i%d)<=len-gap+int(i/d)?0.f:-INFINITY) : (int(rng()%2049)-1024)*0x1p-10f);
            CUDA_CHECK(cudaMemcpy(x.data,a.data(),x.nb[3],cudaMemcpyHostToDevice));
        }else{
            std::vector<float> a(d*n*h);
            for(float &f:a)f=(int(rng()%2049)-1024)*0x1p-10f;
            CUDA_CHECK(cudaMemcpy(x.data,a.data(),x.nb[3],cudaMemcpyHostToDevice));
        }
    };
    alloc(q,D,n,H,GGML_TYPE_F32,true);alloc(k,D,len,4,GGML_TYPE_F16,true);
    alloc(v,D,len,4,GGML_TYPE_F16,true);alloc(m,len,n,1,GGML_TYPE_F16,false);
    alloc(dst,D,H,n,GGML_TYPE_F32,false);
    dst.src[0]=&q;dst.src[1]=&k;dst.src[2]=&v;dst.src[3]=&m;
    dst.op=GGML_OP_FLASH_ATTN_EXT;
    float scale=1.f/sqrtf(float(D));memcpy(dst.op_params,&scale,sizeof(float));
    std::vector<Fn> fn={ggml_cuda_flash_attn_ext,decode32<0,true>,decode32<2,true>,decode32<9,true>,decode32<10,true>,decode32<11,true>,decode32<12,true>,decode32<13,true>,decode32<14,true>,decode32<15,true>,decode32<16,true>,decode32<17,true>,decode32<18,true>,decode32<19,true>,decode32<20,true>,decode32<21,true>};
    std::vector<float> ref(dst.nb[3]/4),a(ref);
    std::vector<std::vector<float>> timings(fn.size());
    std::vector<bool> same(fn.size());
    std::vector<int> unequal(fn.size());
    std::vector<float> err(fn.size());
    cudaEvent_t b,e;CUDA_CHECK(cudaEventCreate(&b));CUDA_CHECK(cudaEventCreate(&e));
    for(unsigned i=0;i<fn.size();i++){
        CUDA_CHECK(cudaMemsetAsync(dst.data,0xff,dst.nb[3],ctx.stream()));
        fn[i](ctx,&dst);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaMemcpy(a.data(),dst.data,dst.nb[3],cudaMemcpyDeviceToHost));
        if(!i)ref=a;
        for(size_t j=0;j<a.size();j++){
            if(memcmp(&a[j],&ref[j],4))++unequal[i];
            err[i]=std::max(err[i],fabsf(a[j]-ref[j]));
        }
        same[i]=!memcmp(ref.data(),a.data(),dst.nb[3]) && std::all_of(a.begin(),a.end(),[](float x){return std::isfinite(x);});
    }
    for(int r=0;r<19;r++)for(unsigned j=0;j<fn.size();j++){
        auto i=(j+r)%fn.size();
        CUDA_CHECK(cudaEventRecord(b,ctx.stream()));
        for(int iter=0;iter<5;++iter)fn[i](ctx,&dst);
        CUDA_CHECK(cudaEventRecord(e,ctx.stream()));CUDA_CHECK(cudaEventSynchronize(e));
        float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,b,e));timings[i].push_back(200*ms);
    }
    for(unsigned i=0;i<fn.size();++i){
        auto &t=timings[i];std::sort(t.begin(),t.end());
        printf("%d,%d,%d,%d,%u,%zu,%d,%d,%.8g,%.3f,%.3f,%.3f\n",len,D,gap,last32,i,ref.size(),int(same[i]),unequal[i],err[i],t[9],t[0],t[18]);fflush(stdout);
    }
    CUDA_CHECK(cudaEventDestroy(b));CUDA_CHECK(cudaEventDestroy(e));
    for(auto x:{&q,&k,&v,&m,&dst})CUDA_CHECK(cudaFree(x->data));
}
}
int main(){
    auto be=ggml_backend_cuda_init(0);
    if(!be||ggml_cuda_info().devices[0].cc!=610)return 1;
    auto &ctx=*(ggml_backend_cuda_context*)be->context;
    puts("depth,width,gap,splits,variant,floats,identical,unequal,max_abs,median_us,min_us,max_us");
    for(int l:{8192,16384})for(int gap:{240,255,170,193,211}){run<256>(ctx,l+256,gap);}
    ggml_backend_free(be);
}
