// Time one example per distinct weight shape on a fixed Q8_1 vector.
// Link the unmodified b13525 MMVQ for the reference, not the test translation unit.
#include "common-context.cuh"
#include "mmvq.cuh"
#include "gguf.h"
#include <random>
#include <algorithm>
#include <vector>
#include <set>
#include <tuple>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>

void permute_pair(void*,int,int,bool,cudaStream_t);
void permute(int,void*,int,bool,cudaStream_t);
bool launch_k(int,int,int,int,const void*,const void*,float*,const float*,cudaStream_t);
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failed: %s\n",#x); exit(1); } } while(0)
int main(int argc, char **argv) {
    CHECK(argc>=2);
    ggml_cuda_set_device(0);
    ggml_backend_cuda_context ctx(0);
    auto stream=ctx.stream();
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::set<std::tuple<int,int,int>> seen;
    std::mt19937 rnd(61);
    printf("name,type,k,rows,trial,mode,repeats,us,weight_GBs,max_abs_diff,bit_equal\n");
    for (int fileid=1;fileid<argc;fileid++) {
      auto model=gguf_init_from_file(argv[fileid],{true,nullptr});
      auto file=fopen(argv[fileid],"rb");
      CHECK(model && file);
      for (int id=0;id<gguf_get_n_tensors(model);id++) {
        const auto *name=gguf_get_tensor_name(model,id);
        auto type=gguf_get_tensor_type(model,id);
        if (!strcmp(name,"token_embd.weight") || type==GGML_TYPE_F32) continue;
        if(type!=GGML_TYPE_Q4_K && type!=GGML_TYPE_Q5_K && type!=GGML_TYPE_Q6_K && type!=GGML_TYPE_Q8_0 && type!=GGML_TYPE_Q4_0)continue;
        
        auto dims=gguf_get_tensor_ne(model,id);
        int k=dims[0],rows=dims[1];
        if (!seen.emplace(int(type),k,rows).second) continue;
        size_t bytes=gguf_get_tensor_size(model,id);
        CHECK(bytes==rows*ggml_row_size(type,k) && bytes<650000000 && k%256==0);
        std::vector<char> w(bytes);
        std::vector<block_q8_1> x(k/32);
        CHECK(!fseek(file,gguf_get_data_offset(model)+gguf_get_tensor_offset(model,id),SEEK_SET));
        CHECK(fread(w.data(),1,bytes,file)==bytes);
        for (auto &a:x) {
            float scale=(rnd()%64+1)/2048.f;
            int sum=0;
            for (auto &v:a.qs) { v=int(rnd()%255)-127; sum+=v; }
            a.ds=__floats2half2_rn(scale,scale*sum);
        }
        auto arena=ggml_init({1024*1024,nullptr,true});
        auto a=ggml_new_tensor_2d(arena,type,k,rows);
        auto b=ggml_new_tensor_1d(arena,GGML_TYPE_F32,k);
        auto y=ggml_new_tensor_1d(arena,GGML_TYPE_F32,rows);
        char *dw,*dx,*packed;
        float *dy;
        CUDA_CHECK(cudaMalloc(&dw,bytes));CUDA_CHECK(cudaMalloc(&packed,bytes));
        CUDA_CHECK(cudaMalloc(&dx,x.size()*sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy,rows*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw,w.data(),bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*sizeof(block_q8_1),cudaMemcpyHostToDevice));
        int nb=bytes/ggml_type_size(type);
        CUDA_CHECK(cudaMemcpy(packed,dw,bytes,cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        permute(type,packed,nb,false,stream);
        permute(type,packed,nb,true,stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<char> check(bytes);
        CUDA_CHECK(cudaMemcpy(check.data(),packed,bytes,cudaMemcpyDeviceToHost));
        if(check!=w){fprintf(stderr,"roundtrip error %s offset %ld\n",name,long(std::mismatch(w.begin(),w.end(),check.begin()).first-w.begin()));return 1;}
        permute(type,packed,nb,false,stream);
        char *pair=nullptr;
        if(type==GGML_TYPE_Q4_0) {
            CUDA_CHECK(cudaMalloc(&pair,bytes));
            CUDA_CHECK(cudaMemcpyAsync(pair,dw,bytes,cudaMemcpyDeviceToDevice,stream));
            permute_pair(pair,nb,k,false,stream);permute_pair(pair,nb,k,true,stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(check.data(),pair,bytes,cudaMemcpyDeviceToHost));
            CHECK(check==w);
            permute_pair(pair,nb,k,false,stream);
        }
        std::vector<float> ref(rows), result(rows);
        int repeats=std::min(192,std::max(1,int(160000000ull/bytes)));
        std::vector<int> modes={0,11,12,13,14,15,16,17,18,19,20};
        if(pair) for(int i=21;i<=36;i++)modes.push_back(i);
        for (int t=-1;t<11;t++) {
            if(t>=0)std::shuffle(modes.begin(),modes.end(),rnd);
            for (int m:modes) {
            CUDA_CHECK(cudaMemsetAsync(dy,255,rows*sizeof(float),stream));
            CUDA_CHECK(cudaEventRecord(start,stream));
            for (int i=0;i<repeats;i++) {
                if (m) CHECK(launch_k(m,type,k,rows,m>=21?pair:packed,dx,dy,nullptr,stream));
                else ggml_cuda_op_mul_mat_vec_q(ctx,a,b,y,dw,nullptr,dx,dy,0,rows,1,k,stream);
            }
            CUDA_CHECK(cudaEventRecord(stop,stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            CUDA_CHECK(cudaMemcpy(result.data(),dy,rows*sizeof(float),cudaMemcpyDeviceToHost));
            if (t==-1 && !m) ref=result;
            double maxdiff=0;
            for (int r=0;r<rows;r++) {
                CHECK(std::isfinite(result[r]));
                maxdiff=std::max(maxdiff,fabs(double(result[r])-ref[r]));
            }
            double us=1000.*ms/repeats;
            if (t>=0) printf("%s,%d,%d,%d,%d,%d,%d,%.7f,%.6f,%.9g,%d\n",name,type,k,rows,t,m,
                repeats,us,bytes/(us*1000),maxdiff,!memcmp(result.data(),ref.data(),rows*sizeof(float)));
        }
        }
        fflush(stdout);
        CUDA_CHECK(cudaFree(dw));if(pair)CUDA_CHECK(cudaFree(pair));CUDA_CHECK(cudaFree(packed)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy));
        ggml_free(arena);
      }
      gguf_free(model); fclose(file);
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
}
