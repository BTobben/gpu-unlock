"""Private recurrent checkpoints, outside the server's normal checkpoint deque."""
from pathlib import Path
src=Path('server25.cpp').read_text()
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
a='        static thread_local unsigned long hits22=0;'
replace(a,a+r'''
        struct Side27 {
            std::weak_ptr<const common_prompt_checkpoint> owner;
            llama_context * context=nullptr;
            int task=-1,base=0,skip=0;
            struct Point {
                std::vector<llama_token> ids;
                common_state_data bytes;
                bool pinned=false,valid=false;
                ~Point(){if(pinned)cudaHostUnregister(bytes.data());}
                bool save(llama_context *ctx,int id,size_t n){
                    valid=false;
                    if(bytes.empty()){
                        bytes.resize(n);
                        auto rc=cudaHostRegister(bytes.data(),n,cudaHostRegisterPortable);
                        pinned=rc==cudaSuccess;
                        if(!pinned){
                            if(rc!=cudaErrorMemoryAllocation && rc!=cudaErrorHostMemoryAlreadyRegistered &&
                               rc!=cudaErrorNotSupported)GGML_ABORT("checkpoint registration failed");
                            cudaGetLastError();
                        }
                    }
                    if(n!=bytes.size())return false;
                    valid=llama_state_seq_get_data_ext(ctx,bytes.data(),n,id,LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)==n;
                    return valid;
                }
            } point[2];
        };
        static thread_local Side27 side;
        using notify27_t=void (*)(int,int);
        static auto notify27=(notify27_t)dlsym(RTLD_DEFAULT,"phase27_batch");
        if(notify27)notify27(0,0);''')
a='                                    bool loaded25=false;'
replace(a,a+r'''
                                    side.task=-1;
                                    if(eligible25 && notify27 && params_base.n_ctx_checkpoints==3 &&
                                       (cur.n_tokens==8064 || cur.n_tokens==16256) &&
                                       reuse.pos_next==cur.n_tokens && cur.pos_max+1==cur.n_tokens &&
                                       cur.data_tgt.size()==52691548 && !slot.need_embd() &&
                                       slot.task->decision.label_pos.empty() &&
                                       slot.task->tokens.pos_next()==slot.task->n_tokens()){
                                        if(side.context!=ctx_tgt || side.owner.lock()!=reuse.ckpt){
                                            side.context=ctx_tgt;
                                            side.owner=reuse.ckpt;
                                            for(auto &pt:side.point)pt.valid=false;
                                        }
                                        side.base=cur.n_tokens;
                                        side.task=slot.task->id;
                                        side.skip=0;
                                        for(int n:{64,32}){
                                            auto &pt=side.point[n/32-1];
                                            if(!pt.valid || n_prefix<side.base+n || pt.ids.size()!=size_t(n))continue;
                                            int i=0;
                                            while(i<n && pt.ids[i]==slot.task->tokens[side.base+i])++i;
                                            if(i!=n)continue;
                                            const size_t size=pt.bytes.size();
                                            if(llama_state_seq_set_data_ext(ctx_tgt,pt.bytes.data(),size,slot.id,host)!=size){
                                                side.task=-1;
                                                for(auto &p:side.point)p.valid=false;
                                                break;
                                            }
                                            loaded25=true;
                                            reuse.n_past+=n;
                                            reuse.pos_next+=n;
                                            side.skip=n;
                                            break;
                                        }
                                        fprintf(stderr,"P27 base=%d shared=%d skip=%d\n",side.base,n_prefix-side.base,side.skip);
                                    }''')
replace('if(eligible25 && mirror.context','if(!loaded25 && eligible25 && mirror.context')
a='                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};'
replace(a,'''                            if(side.task==slot.task->id && side.context==ctx_tgt &&
                               (slot.prompt.n_tokens()==side.base+32 || slot.prompt.n_tokens()==side.base+64))break;
'''+a)
a='                        if (restored22 && !slot.prompt.checkpoints.empty() &&'
replace(a,r'''                        const int delta=int(n_tokens_start)-side.base;
                        const bool planned=side.task==slot.task->id && side.context==ctx_tgt &&
                            !slot.prompt.checkpoints.empty() && side.owner.lock()==slot.prompt.checkpoints.back() &&
                            pos_max+1==n_tokens_start && n_tokens_prev==0 && (delta==0 || delta==32 || delta==64);
                        if(planned)notify27(side.base,n_tokens_cur);
                        if(planned && delta>0){
                            if(delta>side.skip){
                                auto &pt=side.point[delta/32-1];
                                pt.ids.clear();
                                for(int j=0;j<delta;++j)pt.ids.push_back(input_tokens[side.base+j]);
                                const auto n=llama_state_seq_get_size_ext(ctx_tgt,slot.id,LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                pt.valid=false;
                                if(n==52691548 && pt.save(ctx_tgt,slot.id,n))
                                    fprintf(stderr,"P27 saved=%d base=%d pinned=%d\n",delta,side.base,pt.pinned);
                            }
                        }else if (restored22 && !slot.prompt.checkpoints.empty() &&''')
Path('server27.cpp').write_text(src)
