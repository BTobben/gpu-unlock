#pragma once
#include <chrono>
#include "predict19.h"
// A separate, bounded KV cache. Never copy speculative states into the target.
// Keep the proposal model synchronized to the actual verified token stream.
struct Draft16 {
    llama_model *model=nullptr;
    llama_context *ctx=nullptr;
    Vec cached;
    llama_sampler *greedy=nullptr;
    unsigned long gpu_choices=0,host_choices=0;
    long direct=0,extend=0,filtered=0,consult=0;
    int start=0,steps=0,rebuilt=0,discarded=0,width[4]={},hist[4]={};
    double elapsed=0;
    const char* mode=getenv("PASCAL_MODE16");
    using Clock=std::chrono::steady_clock;
    void load(){
        if(ctx)return;
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=99;
        model=llama_model_load_from_file(getenv("PASCAL_DRAFT16"),mp);
        if(!model || llama_model_n_layer(model)!=24 || llama_model_n_embd(model)!=896 ||
           llama_vocab_n_tokens(llama_model_get_vocab(model))<151646)abort();
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=256;cp.n_ubatch=256;cp.n_threads=4;cp.n_threads_batch=4;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        // Argmax belongs to the proposal model only. The 7B sampler is unchanged.
        llama_sampler_seq_config seq{};
        if(getenv("PASCAL_PICK18")){
            greedy=llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(greedy,llama_sampler_init_greedy());
            seq.seq_id=0;seq.sampler=greedy;
            cp.samplers=&seq;cp.n_samplers=1;cp.n_outputs_max_per_seq=1;
        }
        ctx=llama_init_from_model(model,cp);
        if(!ctx)abort();
        fprintf(stderr,"P16 draft loaded mode=%s\n",mode?mode:"adaptive");
    }
    void close(){
        fprintf(stderr,"P19 policy=%s lookup=%ld extension=%ld filtered=%ld neural=%ld\n",mode?mode:"none",direct,extend,filtered,consult);
        if(ctx)llama_free(ctx);
        if(greedy)llama_sampler_free(greedy);
        greedy=nullptr;
        if(model)llama_model_free(model);
        fprintf(stderr,"P18 sampler backend=%lu host=%lu\n",gpu_choices,host_choices);
        ctx=nullptr;model=nullptr;
    }
    void begin(int size){
        if(ctx)report();
        if(ctx)
            llama_memory_clear(llama_get_memory(ctx),false);
        cached.clear();start=std::max(0,size-96);steps=rebuilt=discarded=0;elapsed=0;
        for(int i=0;i<4;i++)width[i]=hist[i]=0;
    }
    void report(){
        if(ctx && steps)fprintf(stderr,"P16 steps=%d refresh=%d discard=%d ms=%.3f widths=%d,%d,%d,%d accepted=%d,%d,%d,%d\n",
            steps,rebuilt,discarded,elapsed,width[0],width[1],width[2],width[3],hist[0],hist[1],hist[2],hist[3]);
    }
    // A fully accepted draft leaves one additional input to evaluate. Feed
    // it and the new target token together, so no extra look-ahead is needed.
    void sync(const Vec &p,T last){
        int n=p.size();
        if(n<start || n-start>1016){
            llama_memory_clear(llama_get_memory(ctx),false);
            start=std::max(0,n-96);cached.clear();
        }
        int keep=0;
        while(keep<n-start && keep<int(cached.size()) && cached[keep]==p[start+keep])keep++;
        if(n-start-keep>=255){
            llama_memory_clear(llama_get_memory(ctx),false);cached.clear();
            start=std::max(0,n-96);keep=0;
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
    // Track the two largest scores per AVX lane, then reduce 16 values.
    // The target does not use this reduction. Resolve draft ties by token id.
    static T best_id(const float *l,float &gap){
        constexpr int end=151643;
        __m256 high=_mm256_set1_ps(-INFINITY),low=high;
        int j=0;
        for(;j+8<=end;j+=8){
            auto a=_mm256_loadu_ps(l+j);
            low=_mm256_max_ps(low,_mm256_min_ps(high,a));
            high=_mm256_max_ps(high,a);
        }
        float top[16];
        _mm256_storeu_ps(top,high);_mm256_storeu_ps(top+8,low);
        float best=-INFINITY,second=best;
        auto update=[&](float x){
            if(x>best){second=best;best=x;}
            else if(x>second)second=x;
        };
        for(float x:top)update(x);
        for(;j<end;j++)update(l[j]);
        if(!std::isfinite(best))return -1;
        gap=best-second;
        for(j=0;j+8<=end;j+=8){
            int mask=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(l+j),_mm256_set1_ps(best),_CMP_EQ_OQ));
            if(mask)return j+__builtin_ctz(mask);
        }
        for(;j<end;j++)if(l[j]==best)return j;
        return -1;
    }
    void propose(const Vec &p,T last,int limit,Vec &out){
        if(limit<=0)return;
        load();
        auto t0=Clock::now();
        const bool selective=!strcmp(mode,"select");
        const bool hybrid=selective||!strcmp(mode,"hybrid");
        T id=hybrid?follow19(p,last):-1;
        if(id>=0){++direct;}
        else {
            ++consult;
            sync(p,last);
            if(greedy){
                id=llama_get_sampled_token_ith(ctx,-1);
                if(id!=LLAMA_TOKEN_NULL)gpu_choices++;
            }
            if(id==LLAMA_TOKEN_NULL){
                const float *l=llama_get_logits(ctx);
                if(!l)abort();
                float gap=0;id=best_id(l,gap);
                host_choices++;
                // Low margin: let the target produce one token without a
                // second verification column. Do not change its sampler.
                if(selective && gap<0.6f){++filtered;id=-1;}
            }
        }
        if(id>=0 && id<151643){
            out.push_back(id);
            if(hybrid && limit>1){
                T second=follow19(p,last,id);
                if(second>=0){out.push_back(second);++extend;}
            }
        }
        width[out.size()]++;
        elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    }
};
static Draft16 draft;
