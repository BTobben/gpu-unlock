// Fixed-input verification experiment. All candidate tokens come from the
// serial greedy run, so verifier throughput is an optimistic upper bound.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <fstream>
#include <string>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <thread>
extern "C" int nvmlInit_v2();
extern "C" int nvmlDeviceGetHandleByIndex_v2(unsigned,void **);
extern "C" int nvmlDeviceGetTemperature(void *,unsigned,unsigned *);
extern "C" int nvmlShutdown();
using namespace std;
using Clock=chrono::steady_clock;
int main(int argc,char **argv){
    assert(argc==3);
    void *dev=nullptr;
    assert(!nvmlInit_v2() && !nvmlDeviceGetHandleByIndex_v2(0,&dev));
    auto cool=[&](){
        for(int i=0;i<600;i++){
            unsigned temp;
            assert(!nvmlDeviceGetTemperature(dev,0,&temp));
            if(temp<=68)return;
            this_thread::sleep_for(chrono::milliseconds(250));
        }
        abort();
    };
    auto mode=(void(*)(int))dlsym(RTLD_DEFAULT,"joint43_set");
    auto hits=(long(*)(int))dlsym(RTLD_DEFAULT,"joint43_calls");
    auto rope=(void(*)(int))dlsym(RTLD_DEFAULT,"rope44_set");
    auto count=(long(*)())dlsym(RTLD_DEFAULT,"rope44_count");
    assert(mode && hits && rope && count);
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    assert(llama_supports_gpu_offload());
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[2],mp);assert(model);
    auto vocab=llama_model_get_vocab(model);
    constexpr int V=248320,N=48;
    assert(llama_vocab_n_tokens(vocab)==V);
    auto cp=llama_context_default_params();
    cp.n_ctx=17408;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;cp.n_threads=cp.n_threads_batch=8;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto ctx=llama_init_from_model(model,cp);assert(ctx);
    auto tokenize=[&](const string &s){
        vector<llama_token> ids(s.size()+64);
        int n=llama_tokenize(vocab,s.data(),s.size(),ids.data(),ids.size(),false,true);
        assert(n>0);ids.resize(n);return ids;
    };
    ifstream in("corpus/prefix.conllu");
    string line,text;
    while(getline(in,line))if(line.rfind("# text = ",0)==0)text+=line.substr(9)+"\n";
    auto prefix=tokenize("<|im_start|>user\n"+text);
    auto suffix=tokenize("\nSchrijf een artikel van 500 woorden over het ontstaan van rivieren en meren.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert(prefix.size()>16384 && suffix.size()<128);
    auto batch=llama_batch_init(128,0,1);
    auto step=[&](llama_token *ids,int n,int pos,bool all){
        batch.n_tokens=n;
        for(int i=0;i<n;++i){
            batch.token[i]=ids[i];batch.pos[i]=pos+i;batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;
            batch.logits[i]=all || i==n-1;
        }
        assert(llama_decode(ctx,batch)==0);
        auto p=llama_get_logits(ctx);assert(p);return p;
    };
    auto top=[](const float *x){return int(max_element(x,x+V)-x);};
    auto state=[&](){
        vector<uint8_t> v(llama_state_seq_get_size(ctx,0));
        assert(!v.empty() && llama_state_seq_get_data(ctx,v.data(),v.size(),0)==v.size());
        return v;
    };
    puts("depth,cols,tokens,ms,different,topdiff,max_abs,q4_calls,q6_calls,other_calls,rope_calls,state_bytes,state_equal");
    vector<float> ref(N*V);
    for(int depth:{8192,16384}){
        rope(0);mode(0);llama_memory_clear(llama_get_memory(ctx),true);
        vector<llama_token> prompt(prefix.begin(),prefix.begin()+depth-suffix.size());
        prompt.insert(prompt.end(),suffix.begin(),suffix.end());
        llama_token tokens[N+1];
        for(int i=0;i<depth;i+=128){
            if(i%1024==0)cool();
            tokens[0]=top(step(prompt.data()+i,128,i,false));
        }
        cool();
        vector<uint8_t> saved(llama_state_seq_get_size(ctx,0));
        assert(!saved.empty() && llama_state_seq_get_data(ctx,saved.data(),saved.size(),0)==saved.size());
        for(int i=0;i<N;i++){
            auto p=step(tokens+i,1,depth+i,true);
            memcpy(ref.data()+i*V,p,V*4);
            tokens[i+1]=top(p);
        }
        auto expected=state();
        for(int c:{1,2,4}){
            cool();
            rope(c!=1);mode(c==1?0:2);
            llama_memory_clear(llama_get_memory(ctx),true);
            assert(llama_state_seq_set_data(ctx,saved.data(),saved.size(),0)==saved.size());
            int diff=0,changed=0;float err=0;double ms=0;
            for(int i=0;i<N;i+=c){
                auto a=Clock::now();
                auto p=step(tokens+i,c,depth+i,true);
                ms+=chrono::duration<double,milli>(Clock::now()-a).count();
                for(int l=0;l<c;l++){
                    auto x=p+l*V,y=ref.data()+(i+l)*V;
                    changed+=top(x)!=tokens[i+l+1];
                    for(int z=0;z<V;z++){
                        assert(isfinite(x[z]) && isfinite(y[z]));
                        diff+=memcmp(x+z,y+z,4)!=0;
                        err=max(err,fabsf(x[z]-y[z]));
                    }
                }
            }
            // Serialization and comparison are outside the timed interval.
            bool same=state()==expected;
            printf("%d,%d,%d,%.5f,%d,%d,%.9g,%ld,%ld,%ld,%ld,%zu,%d\n",
                depth,c,N,ms,diff,changed,err,hits(0),hits(1),hits(2),count(),expected.size(),int(same));
            fflush(stdout);
            if(c!=1)assert(hits(0)>0 && hits(1)>0 && hits(2)>0 && count()>0);
        }
    }
    llama_batch_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();nvmlShutdown();
}
