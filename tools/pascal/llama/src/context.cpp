// Fixed input token stream on every backend. Actual KV entries, no simulated depth.
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <thread>
#include <vector>
#include <random>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
extern "C" int nvmlInit_v2();
extern "C" int nvmlDeviceGetHandleByIndex_v2(unsigned,void**);
extern "C" int nvmlDeviceGetTemperature(void*,unsigned,unsigned*);
extern "C" int nvmlShutdown();
#define OK(a) do { if(!(a)){fprintf(stderr,"failed at %d: %s\n",__LINE__,#a);return 2;} }while(0)
using clock6=std::chrono::steady_clock;
static double now(){return std::chrono::duration<double>(clock6::now().time_since_epoch()).count();}
static void* dev;
static int temperature(){unsigned t=0;if(nvmlDeviceGetTemperature(dev,0,&t))abort();return t;}
static void cool(int target){
    double deadline=now()+160;
    while(temperature()>target){if(now()>deadline)abort();std::this_thread::sleep_for(std::chrono::milliseconds(400));}
}
int main(int argc,char**argv){
    OK(argc==3);
    OK(nvmlInit_v2()==0 && nvmlDeviceGetHandleByIndex_v2(0,&dev)==0);
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[1],mp);OK(model);
    auto cp=llama_context_default_params();
    cp.n_ctx=16640;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=8;cp.n_threads_batch=8;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    bool q8=!strcmp(argv[2],"q8_0");
    OK(q8||!strcmp(argv[2],"f16"));
    cp.type_k=cp.type_v=q8?GGML_TYPE_Q8_0:GGML_TYPE_F16;
    auto ctx=llama_init_from_model(model,cp);OK(ctx);
    auto mem=llama_get_memory(ctx);
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 rnd(61107);
    std::vector<llama_token> ids(16640);
    for(auto &id:ids)id=1000+rnd()%50000;
    auto step=[&](int i,int n) {
        auto batch=llama_batch_get_one(ids.data()+i,n);
        if(llama_decode(ctx,batch))return false;
        llama_synchronize(ctx);return true;
    };
    OK(step(0,128));OK(step(128,1));llama_memory_clear(mem,true);
    int pos=0;
    puts("depth,position,rep,tokens,ns,tps,start_C,finish_C,top1,nll,logits_hash,ctx,cache,prefix_compute_s,prefix_pause_s");
    for(int depth:{8192,16384}){
        double compute=0,begin=now();
        // One single-token warmup ends at depth exactly. No cooldown inside a timed segment.
        while(pos<depth-1){
            if(temperature()>=76)cool(71);
            int n=std::min(128,depth-1-pos);
            double t=now();OK(step(pos,n));compute+=now()-t;pos+=n;
        }
        if(getenv("PASCAL_WARM_CHECK"))setenv("PASCAL_CHECK_ATTN","1",1);
        OK(step(pos,1));pos++;
        if(getenv("PASCAL_WARM_CHECK"))unsetenv("PASCAL_CHECK_ATTN");
        OK(llama_memory_seq_pos_max(mem,0)==depth-1);
        cool(65);
        double pause=now()-begin-compute;
        for(int rep=0;rep<2;rep++){
            int start=pos;
            OK(llama_memory_seq_pos_max(mem,0)==start-1);
            int temp=temperature();
            auto t0=clock6::now();
            for(int j=0;j<64;j++){OK(step(pos,1));pos++;}
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(clock6::now()-t0).count();
            int finish=temperature();
            OK(llama_memory_seq_pos_max(mem,0)==pos-1);
            auto z=llama_get_logits_ith(ctx,-1);OK(z);
            int top=std::max_element(z,z+vocab)-z;
            double total=0;uint64_t hash=14695981039346656037ull;
            for(int i=0;i<vocab;i++){
                OK(std::isfinite(z[i]));total+=std::exp(double(z[i])-z[top]);
                uint32_t bits;memcpy(&bits,&z[i],4);hash=(hash^bits)*1099511628211ull;
            }
            printf("%d,%d,%d,64,%lld,%.8f,%d,%d,%d,%.12g,%016llx,%u,%s,%.5f,%.5f\n",depth,start,
                   rep+1,(long long)ns,64e9/ns,temp,finish,top,std::log(total)+z[top]-z[ids[pos]],
                   (unsigned long long)hash,llama_n_ctx(ctx),argv[2],compute,pause);
            fflush(stdout);
        }
    }
    llama_free(ctx);llama_model_free(model);llama_backend_free();nvmlShutdown();
}
