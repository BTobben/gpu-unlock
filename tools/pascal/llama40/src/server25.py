"""b13525 single-slot server. Retain the canonical host copy for every snapshot."""
from pathlib import Path
src=Path('server24.cpp').read_text()
a='if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||'
assert src.count(a)==1
src=src.replace(a,r'''// ON_DEVICE has one entry per sequence. Publish metadata only after
                                    // a complete copy. The immutable host object is the cache key.
                                    struct Mirror25 {
                                        std::weak_ptr<const common_prompt_checkpoint> owner;
                                        llama_context * context=nullptr;
                                        std::vector<uint8_t> header;
                                        size_t allocated=0;
                                        int saved=0,hits=0,skips=0;
                                        ~Mirror25(){fprintf(stderr,"P25 mirror saved=%d hits=%d skipped=%d bytes=%zu\n",saved,hits,skips,allocated);}
                                    };
                                    static thread_local Mirror25 mirror;
                                    constexpr auto host=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                                    constexpr auto gpu=host | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
                                    const bool eligible25=single22 && slot.id==0 && !ctx_dft &&
                                        cur.id_task!=-1 && cur.n_tokens==reuse.n_past &&
                                        cur.n_tokens>=1024 && slot.task->n_tokens()==cur.n_tokens+128 &&
                                        cur.data_tgt.size()>=(1u<<20) && cur.data_tgt.size()<=(56u<<20);
                                    bool loaded25=false;
                                    if(eligible25 && mirror.context==ctx_tgt && mirror.owner.lock()==reuse.ckpt){
                                        const auto n=mirror.header.size();
                                        loaded25=n>0 && llama_state_seq_set_data_ext(ctx_tgt,mirror.header.data(),n,slot.id,gpu)==n;
                                        if(loaded25)++mirror.hits;
                                        else mirror.owner.reset();
                                    }
                                    if(!loaded25){
                                        loaded25=cur.load_tgt(ctx_tgt,slot.id,host);
                                        if(eligible25 && loaded25){
                                            size_t available,total;
                                            const auto n=llama_state_seq_get_size_ext(ctx_tgt,slot.id,gpu);
                                            if(n && n<(1u<<20) && cudaMemGetInfo(&available,&total)==cudaSuccess &&
                                               available>(212u<<20)+((mirror.context==ctx_tgt &&
                                                 mirror.allocated==cur.data_tgt.size())?0:cur.data_tgt.size())){
                                                mirror.owner.reset();
                                                mirror.header.resize(n);
                                                if(llama_state_seq_get_data_ext(ctx_tgt,mirror.header.data(),n,slot.id,gpu)==n){
                                                    mirror.owner=reuse.ckpt;
                                                    mirror.context=ctx_tgt;
                                                    mirror.allocated=cur.data_tgt.size();
                                                    ++mirror.saved;
                                                }else ++mirror.skips;
                                            }else ++mirror.skips;
                                        }
                                    }
                                    if (!loaded25 ||''')
Path('server25.cpp').write_text(src)
