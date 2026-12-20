// Direct calls to the official binary's MMVQ and to the one-warp kernel.
// All inputs are already on GPU, in identical Q8_0 and Q8_1 layouts.
#include "common-context.cuh"
#include "mmvq.cuh"
#include "gguf.h"
#include <random>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>

void pascal_launch(const void*,const void*,float*,int,int,const float*,const void*,cudaStream_t);
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"failed: %s\n",#x); exit(1); } } while(0)
int main(int argc, char **argv) {
    REQUIRE(argc==3);
    ggml_context *meta=nullptr;
    auto model=gguf_init_from_file(argv[1],{true,&meta});
    auto file=fopen(argv[1],"rb");
    REQUIRE(model && file);
    ggml_cuda_set_device(0);
    ggml_backend_cuda_context ctx(0);
    auto stream=ctx.stream();
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 rnd(61);
    printf("name,rows,k,trial,backend,repeats,us,weight_GBs,max_abs_diff,rel_l2_vs_cpu\n");
    for (const char *name: {"synthetic","blk.0.attn_q.weight","blk.0.attn_k.weight",
                           "blk.0.ffn_up.weight","blk.0.ffn_down.weight","output.weight"}) {
        const bool synth=!strcmp(name,"synthetic");
        auto info=ggml_get_tensor(meta,name);
        int k=synth?4096:info?info->ne[0]:0, rows=synth?4096:info?info->ne[1]:0;
        REQUIRE(k && rows && !(k%32) && (synth || info->type==GGML_TYPE_Q8_0));
        int nb=k/32;
        size_t bytes=size_t(rows)*nb*sizeof(block_q8_0);
        std::vector<block_q8_0> w(size_t(rows)*nb);
        std::vector<block_q8_1> x(nb);
        if (synth) {
            for (auto &a:w) {
                a.d=__float2half(1.f);
                for (auto &v:a.qs) v=int(rnd()%15)-7;
            }
        } else {
            auto id=gguf_find_tensor(model,name);
            REQUIRE(id>=0 && gguf_get_tensor_size(model,id)==bytes);
            REQUIRE(!fseek(file,gguf_get_data_offset(model)+gguf_get_tensor_offset(model,id),SEEK_SET));
            REQUIRE(fread(w.data(),1,bytes,file)==bytes);
        }
        for (auto &a:x) {
            float scale=synth?1.f:(rnd()%64+1)/2048.f;
            int sum=0;
            for (auto &v:a.qs) { v=synth?int(rnd()%15)-7:int(rnd()%255)-127; sum+=v; }
            a.ds=__floats2half2_rn(scale,scale*sum);
        }
        std::vector<double> truth(rows);
        for (int r=0;r<rows;r++) for (int b=0;b<nb;b++) {
            auto &a=w[r*nb+b];
            int s=0;
            for (int j=0;j<32;j++) s+=int(a.qs[j])*x[b].qs[j];
            truth[r]+=double(s)*__half2float(a.d)*__low2float(x[b].ds);
        }
        auto arena=ggml_init({1024*1024,nullptr,true});
        auto a=ggml_new_tensor_2d(arena,GGML_TYPE_Q8_0,k,rows);
        auto b=ggml_new_tensor_1d(arena,GGML_TYPE_F32,k);
        auto y=ggml_new_tensor_1d(arena,GGML_TYPE_F32,rows);
        char *dw,*dx;
        float *dy;
        CUDA_CHECK(cudaMalloc(&dw,bytes));
        CUDA_CHECK(cudaMalloc(&dx,nb*sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy,rows*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw,w.data(),bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx,x.data(),nb*sizeof(block_q8_1),cudaMemcpyHostToDevice));
        CUmodule mod{};
        CUfunction raw_kernel{};
        char *raw=nullptr;
        if (synth) {
            std::vector<int8_t> in(size_t(k)*(rows+1));
            for (size_t i=0;i<w.size();++i) memcpy(in.data()+32*i,w[i].qs,32);
            for (int i=0;i<nb;++i) memcpy(in.data()+k*rows+32*i,x[i].qs,32);
            CUDA_CHECK(cudaMalloc(&raw,in.size()));
            CUDA_CHECK(cudaMemcpy(raw,in.data(),in.size(),cudaMemcpyHostToDevice));
            CU_CHECK(cuModuleLoad(&mod,argv[2]));
            CU_CHECK(cuModuleGetFunction(&raw_kernel,mod,"mv_int8"));
        }
        auto launch=[&](int custom) {
            if (custom==2) {
                void *args[]={&dy,&raw};
                CU_CHECK(cuLaunchKernel(raw_kernel,512,1,1,256,1,1,0,stream,args,nullptr));
                return;
            }
            if (custom) pascal_launch(dw,dx,dy,rows,k,nullptr,nullptr,stream);
            else ggml_cuda_op_mul_mat_vec_q(ctx,a,b,y,dw,nullptr,dx,dy,0,rows,1,k,stream);
        };
        std::vector<float> ref(rows), result(rows);
        int repeats=std::min(1024,std::max(16,int(2500000000ull/bytes)));
        for (int t=-1;t<12;t++) for (int j=0;j<(synth?3:2);j++) {
            int custom=t<0?j:(j+t)%(synth?3:2);
            CUDA_CHECK(cudaMemsetAsync(dy,255,rows*sizeof(float),stream));
            CUDA_CHECK(cudaEventRecord(start,stream));
            for (int i=0;i<repeats;i++) launch(custom);
            CUDA_CHECK(cudaEventRecord(stop,stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            CUDA_CHECK(cudaMemcpy(result.data(),dy,rows*sizeof(float),cudaMemcpyDeviceToHost));
            if (t==-1 && !custom) ref=result;
            double norm=0,err=0,maxdiff=0;
            for (int r=0;r<rows;r++) {
                if (custom==2) {
                    int32_t value;
                    memcpy(&value,&result[r],4);
                    result[r]=float(value);
                }
                REQUIRE(std::isfinite(result[r]));
                norm+=truth[r]*truth[r];
                err+=(truth[r]-result[r])*(truth[r]-result[r]);
                maxdiff=std::max(maxdiff,fabs(double(result[r])-ref[r]));
            }
            REQUIRE(sqrt(err/norm)<1e-5 && (!synth || err==0));
            double us=1000.*ms/repeats;
            if (t>=0) printf("%s,%d,%d,%d,%s,%d,%.7f,%.6f,%.9g,%.9g\n",name,rows,k,t,
                custom==2?"raw":custom?"pascal":"stock",repeats,us,(custom==2?size_t(k)*rows:bytes)/(us*1000),maxdiff,sqrt(err/norm));
        }
        fflush(stdout);
        if (synth) { CUDA_CHECK(cudaFree(raw)); CU_CHECK(cuModuleUnload(mod)); }
        CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy));
        ggml_free(arena);
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    gguf_free(model); ggml_free(meta); fclose(file);
}
