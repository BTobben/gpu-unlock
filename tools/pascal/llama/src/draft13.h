#pragma once
#include <chrono>
// A separate, bounded KV cache. Never copy speculative states into the target.
// Keep the proposal model synchronized to the actual verified token stream.
struct Draft13 {
    llama_model *model=nullptr;
    llama_context *ctx=nullptr;
    Vec cached;
    int start=0,steps=0,rebuilt=0,discarded=0,width[4]={},hist[4]={};
    double elapsed=0;
    const char* mode=getenv("PASCAL_MODE13");
    using Clock=std::chrono::steady_clock;
    void load(){
        if(ctx)return;
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=99;
        model=llama_model_load_from_file(getenv("PASCAL_DRAFT13"),mp);
        if(!model || llama_model_n_layer(model)!=24 || llama_model_n_embd(model)!=896 ||
           llama_vocab_n_tokens(llama_model_get_vocab(model))<151646)abort();
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=256;cp.n_ubatch=256;cp.n_threads=4;cp.n_threads_batch=4;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx=llama_init_from_model(model,cp);
        if(!ctx)abort();
        fprintf(stderr,"P13 draft loaded mode=%s\n",mode?mode:"joint");
    }
    void close(){
        if(ctx)llama_free(ctx);
        if(model)llama_model_free(model);
        ctx=nullptr;model=nullptr;
    }
    void begin(int size){
        if(!getenv("PASCAL_DRAFT13"))return;
        load();
        llama_memory_clear(llama_get_memory(ctx),false);
        cached.clear();start=std::max(0,size-128);steps=rebuilt=discarded=0;elapsed=0;
        for(int i=0;i<4;i++)width[i]=hist[i]=0;
    }
    void report(){
        if(ctx)fprintf(stderr,"P13 steps=%d refresh=%d discard=%d ms=%.3f widths=%d,%d,%d,%d accepted=%d,%d,%d,%d\n",
            steps,rebuilt,discarded,elapsed,width[0],width[1],width[2],width[3],hist[0],hist[1],hist[2],hist[3]);
    }
    // A fully accepted draft leaves one additional input to evaluate. Feed
    // it and the new target token together, so no extra look-ahead is needed.
    void sync(const Vec &p,T last){
        int n=p.size();
        if(n<start || n-start>1016){
            llama_memory_clear(llama_get_memory(ctx),false);
            start=std::max(0,n-128);cached.clear();
        }
        int keep=0;
        while(keep<n-start && keep<int(cached.size()) && cached[keep]==p[start+keep])keep++;
        if(n-start-keep>=255){
            llama_memory_clear(llama_get_memory(ctx),false);cached.clear();
            start=std::max(0,n-128);keep=0;
        }
        if(keep<int(cached.size())){
            discarded+=cached.size()-keep;
            if(!llama_memory_seq_rm(llama_get_memory(ctx),0,keep,-1))abort();
            cached.resize(keep);
        }
        if(!keep)rebuilt++;
        cached.insert(cached.end(),p.begin()+start+keep,p.end());
        cached.push_back(last);
        evaluate(keep);
    }
    void evaluate(int first){
        auto batch=llama_batch_get_one(cached.data()+first,int(cached.size())-first);
        if(llama_decode(ctx,batch))abort();
        steps++;
    }
    // Top-two margin from the small model only. The server still checks
    // every token against the target logits and stops at the first mismatch.
    void propose(const Vec &p,T last,int limit,Vec &out,const double *success,const double *attempts){
        auto t0=Clock::now();
        if(mode && (!strcmp(mode,"single")||!strcmp(mode,"mono")))limit=std::min(limit,1);
        if(mode && (!strcmp(mode,"pair")||!strcmp(mode,"duo")))limit=std::min(limit,2);
        if(limit>0)sync(p,last);
        double survival=1.;
        for(int i=0;i<limit;i++){
            const float *l=llama_get_logits_ith(ctx,-1);
            if(!l)abort();
            float best=-INFINITY,second=-INFINITY;T id=-1;
            for(int j=0;j<151643;j++){
                if(l[j]>best){second=best;best=l[j];id=j;}
                else if(l[j]>second)second=l[j];
            }
            if(id<0 || !std::isfinite(best))break;
            const double prior=(success[i]+2)/(attempts[i]+3);
            const double prob=std::clamp(.24+.54*(1-std::exp(-.65*(best-second)))+.32*(prior-.50),.15,.97);
            survival*=prob;
            if(mode && (!strcmp(mode,"joint")||!strcmp(mode,"packed"))){
                if(i && survival<(i==1?.18:.24))break;
            }
            out.push_back(id);
            if(i+1==limit)break;
            if(mode && (!strcmp(mode,"joint")||!strcmp(mode,"packed")) &&
               survival*(.48+.18*prior)<(i==0?.23:.29))break;
            cached.push_back(id);
            evaluate(int(cached.size())-1);
        }
        width[out.size()]++;
        elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    }
};
static Draft13 draft13;
