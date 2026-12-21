#pragma once
#include "ssm-conv.cuh"
#include <cstring>
#include <cstdlib>
namespace {
// b13525 hybrid PARTIAL_ONLY, one slot, no replay. Only metadata is
// inherited. Never publish a snapshot until all 48 payloads are complete.
constexpr size_t R30=3*8192*sizeof(float),S30=32*128*128*sizeof(float);
constexpr int L30=24;
static_assert(28+L30*(24+R30+S30)==52691548);
__global__ void history30(float *dst,const float *src,int pitch){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<8192)for(int j=0;j<3;j++)dst[3*i+j]=src[i*pitch+32+j];
}
struct Capture30 {
    struct Ring {
        float *scratch=nullptr;
        cudaEvent_t ready=nullptr,drained=nullptr;
        cudaStream_t producer=nullptr;
    } ring[2];
    cudaStream_t copy=nullptr;
    uint8_t *r[L30]={},*s[L30]={};
    int n=0,conv=0,steps=0,issued=0,completed=0,waits=0;
    bool bad=false;
    ~Capture30(){
        if(copy){
            cudaStreamSynchronize(copy);
            for(auto &b:ring){
                cudaEventDestroy(b.ready);
                cudaEventDestroy(b.drained);
                cudaFree(b.scratch);
            }
            cudaStreamDestroy(copy);
        }
        fprintf(stderr,"P30 snapshots=%d complete=%d waits=%d\n",issued,completed,waits);
    }
    bool start(uint8_t *out,const uint8_t *base,int pos,int delta){
        if(n || !out || !base || (pos!=8064 && pos!=16256) || (delta!=0 && delta!=32))return false;
        uint32_t header[]={0xaf143cd8u,0,1,uint32_t(pos-1),0,0,32};
        if(memcmp(base,header,28))return false;
        header[3]+=delta+32;
        memcpy(out,header,28);
        size_t at=28;
        for(int pass=0;pass<2;pass++)for(int i=0;i<L30;i++){
            const size_t bytes=pass?S30:R30;
            const uint32_t desc[]={GGML_TYPE_F32,uint32_t(bytes),0};
            if(memcmp(base+at,desc,12))return false;
            memcpy(out+at,desc,12);
            (pass?s:r)[i]=out+at+12;
            at+=bytes+12;
        }
        if(!copy){
            size_t free,total;
            CUDA_CHECK(cudaMemGetInfo(&free,&total));
            if(free<(160u<<20)+2*(S30+R30))return false;
            CUDA_CHECK(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
            for(auto &b:ring){
                CUDA_CHECK(cudaMalloc(&b.scratch,R30+S30));
                CUDA_CHECK(cudaEventCreateWithFlags(&b.ready,cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&b.drained,cudaEventDisableTiming));
            }
        }
        n=124-delta;bad=false;conv=steps=0;++issued;
        return true;
    }
    void history(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
        if(!n || bad)return;
        auto t=dst->src[0],w=dst->src[1];
        char name[64];
        snprintf(name,sizeof(name),"blk.%d.ssm_conv1d.weight",conv+conv/3);
        if(conv!=steps || conv>=L30 || !w || strcmp(w->name,name) || !t ||
           t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0]!=n+3 ||
           t->ne[1]!=8192 || !ggml_is_matrix(t) || ctx.device!=0){
            fprintf(stderr,"P30 rejected conv=%d name=%s n=%d\n",conv,w?w->name:"?",n);
            bad=true;return;
        }
        auto &b=ring[conv%2];
        b.producer=ctx.stream();
        if(conv>=2)CUDA_CHECK(cudaStreamWaitEvent(b.producer,b.drained,0));
        history30<<<32,256,0,b.producer>>>(b.scratch,(const float*)t->data,n+3);
        CUDA_CHECK(cudaGetLastError());
        ++conv;
    }
    float *output(int tokens,int heads,cudaStream_t st){
        if(!n || bad)return nullptr;
        if(conv!=steps+1 || steps>=L30 || tokens!=n || heads!=32 || ring[steps%2].producer!=st){
            bad=true;return nullptr;
        }
        return ring[steps%2].scratch+R30/sizeof(float);
    }
    void send(cudaStream_t st){
        auto &b=ring[steps%2];
        CUDA_CHECK(cudaEventRecord(b.ready,st));
        CUDA_CHECK(cudaStreamWaitEvent(copy,b.ready,0));
        CUDA_CHECK(cudaMemcpyAsync(r[steps],b.scratch,R30,cudaMemcpyDeviceToHost,copy));
        CUDA_CHECK(cudaMemcpyAsync(s[steps],b.scratch+R30/sizeof(float),S30,cudaMemcpyDeviceToHost,copy));
        CUDA_CHECK(cudaEventRecord(b.drained,copy));
        ++steps;
    }
    bool finish(){
        if(!n)return false;
        auto status=cudaStreamQuery(copy);
        if(status==cudaErrorNotReady){++waits;CUDA_CHECK(cudaStreamSynchronize(copy));}
        else CUDA_CHECK(status);
        const bool ok=!bad && conv==L30 && steps==L30;
        if(ok)++completed;
        fprintf(stderr,"P30 n=%d conv=%d state=%d ready=%d\n",n,conv,steps,ok);
        n=0;return ok;
    }
};
thread_local Capture30 cap;
}
extern "C" bool phase30_begin(uint8_t *dst,const uint8_t *src,int base,int delta){
    return cap.start(dst,src,base,delta);
}
extern "C" bool phase30_finish(){return cap.finish();}
void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context &ctx,ggml_tensor *dst,ggml_tensor *bias,ggml_tensor *silu){
    static auto ref=(decltype(&ggml_cuda_op_ssm_conv))dlsym(RTLD_NEXT,"_Z21ggml_cuda_op_ssm_convR25ggml_backend_cuda_contextP11ggml_tensorS2_S2_");
    if(!ref)abort();
    cap.history(ctx,dst);
    ref(ctx,dst,bias,silu);
}
