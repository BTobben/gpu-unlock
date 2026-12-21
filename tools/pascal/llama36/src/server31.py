"""Generate the one-slot b13525 scheduler from the phase 30 generator output."""
from pathlib import Path
src=Path('server30.cpp').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
def block(a,b,replacement):
    global src
    i=src.index(a)
    j=src.index(b,i)
    src=src[:i]+replacement+src[j:]
sub('bool build64=false,terminal=true;',r'''bool refresh=false,terminal=true;
            int hot=-1,writer=-1,writes=0,reads=0,verified=0,loads=0;
            llama_context *allocated=nullptr;
            std::vector<uint8_t> header;
            ~Side27(){
                fprintf(stderr,"P31 loads=%d writes=%d reads=%d checked=%d header=%zu\n",loads,writes,reads,verified,header.size());
            }
            void reset(llama_context *ctx,const std::shared_ptr<const common_prompt_checkpoint> &base_ptr){
                if(context!=ctx || owner.lock()!=base_ptr){
                    context=ctx;owner=base_ptr;hot=-1;
                    for(auto &pt:point)pt.valid=false;
                }
                base=base_ptr->n_tokens;
            }''')
sub('} point[2];','} point[count31];')
sub('bool (*)(uint8_t *,const uint8_t *,int,int)','bool (*)(uint8_t **,const uint8_t *,int,int)')
sub('"phase30_begin"','"phase31_begin"')
sub('"phase30_finish"','"phase31_finish"')
sub('slots[0].task->id==side.task','slots[0].task->id==side.writer')
block('            auto &pt=side.point[side.pending];','            side.pending=-1;',r'''            const bool ok=finish30() && !side.owner.expired() && side.context==ctx_tgt;
            for(int i=0;i<count31;i++)if(points31[i]>side.pending)side.point[i].valid=ok;
            fprintf(stderr,"P31 published base=%d after=%d complete=%d\n",side.base,side.pending,ok);
''')
block('                                        if(side.context!=ctx_tgt || side.owner.lock()!=reuse.ckpt){','                                    if(!loaded25)loaded25=cur.load_tgt',r'''                                        side.reset(ctx_tgt,reuse.ckpt);
                                        side.task=slot.task->id;
                                        side.skip=0;
                                        int shared=n_prefix-side.base;
                                        bool device=false;
                                        side.refresh=false;
                                        for(int i=count31-1;i>=0;--i){
                                            const int n=points31[i];
                                            if(shared<n)continue;
                                            auto &pt=side.point[i];
                                            bool match=pt.valid && pt.ids.size()==size_t(n);
                                            for(int j=0;match && j<n;++j)match=pt.ids[j]==slot.task->tokens[side.base+j];
                                            if(!match){side.refresh=true;continue;}
                                            // The only owner of the ON_DEVICE slot for sequence 0 is
                                            // this scheduler. It is invalidated before any overwrite.
                                            constexpr auto gpu=host|LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
                                            device=side.hot==i;
                                            const auto size=pt.bytes.size();
                                            if(device && llama_state_seq_set_data_ext(ctx_tgt,side.header.data(),side.header.size(),slot.id,gpu)!=side.header.size()){
                                                side.hot=-1;device=false;
                                            }
                                            if(!device && llama_state_seq_set_data_ext(ctx_tgt,pt.bytes.data(),size,slot.id,host)!=size){
                                                side.task=-1;side.hot=-1;
                                                for(auto &p:side.point)p.valid=false;
                                                break;
                                            }
                                            ++side.loads;
                                            if(device)++side.reads;
                                            if(getenv("TRACE20")){
                                                // Read back every restored tensor, including GPU-only hits.
                                                std::vector<uint8_t> back(size);
                                                if(llama_state_seq_get_data_ext(ctx_tgt,back.data(),size,slot.id,host)!=size ||
                                                   memcmp(back.data(),pt.bytes.data(),size))GGML_ABORT("P31 restore mismatch");
                                                ++side.verified;
                                            }
                                            if(!device && !getenv("P31_HOST_ONLY")){
                                                size_t avail,total;
                                                size_t h=llama_state_seq_get_size_ext(ctx_tgt,slot.id,gpu);
                                                if(h>0 && h<(1u<<20) && cudaMemGetInfo(&avail,&total)==cudaSuccess &&
                                                   avail>(192u<<20)+(side.allocated==ctx_tgt?0:size)){
                                                    side.hot=-1;side.header.resize(h);
                                                    if(llama_state_seq_get_data_ext(ctx_tgt,side.header.data(),h,slot.id,gpu)==h){
                                                        side.hot=i;side.allocated=ctx_tgt;++side.writes;
                                                    }
                                                }
                                            }
                                            loaded25=true;
                                            reuse.n_past+=n;reuse.pos_next+=n;
                                            side.skip=n;
                                            break;
                                        }
                                        side.terminal=shared>=124;
                                        side.refresh=side.refresh || side.skip==0;
                                        fprintf(stderr,"P31 base=%d shared=%d skip=%d gpu=%d refresh=%d\n",
                                                side.base,shared,side.skip,device,side.refresh);
                                    }
''')
sub('(delta==0 || delta==32 || delta==64);','delta==side.skip;')
block('                        // Everything up to the final four tokens','                        if(planned && delta>0){',r'''                        // Capture on the initial background as well as after an edit.
                        // A partial or interrupted batch must never publish usable points.
                        auto capture31=[&](int done){
                            if(side.pending>=0 || !begin30 || !finish30 || !notify27 || !single22 ||
                               slot.id!=0 || n_tokens_prev!=0 || n_tokens_cur!=124-done ||
                               slot.task->n_tokens()!=n_tokens_start+128-done || pos_max+1!=n_tokens_start ||
                               params_base.n_ctx_checkpoints!=3 || slot.prompt.checkpoints.empty() ||
                               slot.need_embd() || !slot.task->decision.label_pos.empty() ||
                               slot.task->tokens.pos_next()!=slot.task->n_tokens())return;
                            auto base=slot.prompt.checkpoints.back();
                            if(base->n_tokens!=n_tokens_start-done || base->id_task<0 ||
                               (base->n_tokens!=8064 && base->n_tokens!=16256) ||
                               base->pos_max+1!=base->n_tokens || base->data_tgt.size()!=52691548)return;
                            side.reset(ctx_tgt,base);
                            uint8_t *targets[count31]={};
                            for(int i=0;i<count31;++i)if(points31[i]>done){
                                if(side.hot==i)side.hot=-1;
                                auto &pt=side.point[i];
                                if(!pt.prepare(base->data_tgt.size()))return;
                                pt.ids.clear();
                                for(int j=0;j<points31[i];++j)pt.ids.push_back(input_tokens[side.base+j]);
                                targets[i]=pt.bytes.data();
                            }
                            if(begin30(targets,base->data_tgt.data(),side.base,done)){
                                side.writer=slot.task->id;side.pending=done;side.first=true;
                            }
                        };
                        if(planned && side.refresh)capture31(delta);
''')
sub('                            create_checkpoint23(slot, n_tokens_cur, pos_min, pos_max);','''                            create_checkpoint23(slot, n_tokens_cur, pos_min, pos_max);
                            if(!planned && n_tokens_cur==124)capture31(0);''')
# Never drop the native checkpoint at -4. Otherwise an extension of
# this prompt replays 124 extra positions, changing the numerical path.
block('                        } else if (side.task>=0 && side.task==slot.task->id', '                        } else {\n                            create_checkpoint23', '')
sub('bool refresh=false,terminal=true;', 'bool refresh=false;')
sub('                                        side.terminal=shared>=124;\n','')
Path('server31.cpp').write_text('#include "points31.h"\n'+src)
