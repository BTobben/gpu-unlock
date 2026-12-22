"""b13525. Keep the 22 checkpoint rules. Recycle storage only after the final owner drops it."""
from pathlib import Path
src=Path('server22.cpp').read_text()
assert src.count('create_checkpoint(')==2
src=src.replace('create_checkpoint(', 'create_checkpoint23(')
old='        auto ckpt = std::make_shared<common_prompt_checkpoint>();'
i=src.index(old,src.index('void create_checkpoint23('))
src=src[:i]+r'''        // A separate lease for each live snapshot. Never share bytes
        // between two live checkpoints, even when the sizes match.
        struct Storage23 {
            common_state_data bytes;
            bool pinned=false;
            ~Storage23(){if(pinned)cudaHostUnregister(bytes.data());}
        };
        struct Pool23 {
            std::mutex mutex;
            std::vector<std::shared_ptr<Storage23>> free;
            long created=0, pinned=0, reused=0;
            ~Pool23(){fprintf(stderr,"P23 checkpoint allocations=%ld pinned=%ld recycled=%ld\n",created,pinned,reused);}
        };
        static thread_local auto local=std::make_shared<Pool23>();
        auto pool=local;
        auto ckpt=std::make_shared<common_prompt_checkpoint>();
        const auto flags23=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        const size_t size23=llama_state_seq_get_size_ext(ctx_tgt,slot.id,flags23);
        if(slots.size()==1 && !ctx_dft && params_base.n_ctx_checkpoints==3 &&
           size23>0 && size23<=(56u<<20)){
            std::shared_ptr<Storage23> block;
            {
                std::lock_guard<std::mutex> lock(pool->mutex);
                for(auto it=pool->free.begin();it!=pool->free.end();++it){
                    if((*it)->bytes.size()==size23){
                        block=std::move(*it);
                        pool->free.erase(it);
                        ++pool->reused;
                        break;
                    }
                }
            }
            if(!block){
                block=std::make_shared<Storage23>();
                block->bytes.resize(size23);
                ++pool->created;
                auto result=cudaHostRegister(block->bytes.data(),size23,cudaHostRegisterPortable);
                if(result==cudaSuccess){block->pinned=true;++pool->pinned;}
                else if(result==cudaErrorMemoryAllocation || result==cudaErrorHostMemoryAlreadyRegistered ||
                        result==cudaErrorNotSupported){cudaGetLastError();}
                else GGML_ABORT("unexpected checkpoint registration error: %s",cudaGetErrorString(result));
            }
            ckpt=std::shared_ptr<common_prompt_checkpoint>(new common_prompt_checkpoint(),
                [pool,block](common_prompt_checkpoint *p){
                    block->bytes.swap(p->data_tgt);
                    delete p;
                    std::lock_guard<std::mutex> lock(pool->mutex);
                    if(pool->free.size()<3)pool->free.push_back(block);
                });
            ckpt->data_tgt.swap(block->bytes);
        }
''' +src[i+len(old):]
old='        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);'
assert src.count(old)==1
src=src.replace(old,'''        if(!cur.data_tgt.empty()){
            if(llama_state_seq_get_data_ext(ctx_tgt,cur.data_tgt.data(),size23,slot.id,flags23)!=size23)
                GGML_ABORT("unexpected checkpoint size");
        }else{
            cur.update_tgt(ctx_tgt,slot.id,flags23);
        }''')
Path('server23.cpp').write_text('#include <cuda_runtime_api.h>\n#include <mutex>\n'+src)
# Keep exactly the suffix retained by the default greedy chain's two
# history buffers. This is sampler bookkeeping, never the model input.
text=Path('server23.cpp').read_text()
i=text.index('    void init_sampler() const {')
j=text.index('    bool need_embd() const {',i)
body=text[i:j].replace('void init_sampler()', 'void init_sampler23()')
key='        for (int i = 0; i < (int) prompt.tokens.size(); i++) {'
assert body.count(key)==1
body=body.replace(key,r'''        int first23=0;
        const auto &p=task->params.sampling;
        static const auto defaults=common_params_sampling().samplers;
        // b13525: common_sampler_accept(...,false) never enters the
        // grammar or budget sampler. Penalization and DRY are off. Keep
        // the complete retained history nevertheless. All other paths
        // use the original loop, including special sampler chains.
        if(!p.backend_sampling && p.samplers==defaults && p.temp==0.f &&
           p.mirostat==0 && p.top_k==40 && p.n_probs==0 && p.top_n_sigma<0 &&
           p.penalty_repeat==1 && p.penalty_freq==0 && p.penalty_present==0 &&
           p.dry_multiplier==0 && p.logit_bias.empty() && !p.ignore_eos &&
           !p.grammar_lazy && common_grammar_value(p.grammar).empty() &&
           p.reasoning_budget_tokens<0 && !p.reasoning_control &&
           p.n_prev>=0 && p.penalty_last_n>=0){
            int remaining=std::max({32,p.n_prev,p.penalty_last_n});
            first23=(int)prompt.tokens.size();
            while(first23>0 && remaining>0){
                if(prompt.tokens[--first23]!=LLAMA_TOKEN_NULL)--remaining;
            }
            if(first23>0)fprintf(stderr,"P23 sampler total=%d start=%d\n",(int)prompt.tokens.size(),first23);
        }
        for(int i=first23;i<(int)prompt.tokens.size();++i){''')
text=text[:j]+body+text[j:]
key='                        slot.init_sampler();'
assert text.count(key)==1
Path('server23.cpp').write_text(text.replace(key,'                        slot.init_sampler23();'))
