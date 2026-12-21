"""Schedule intermediate snapshots inside the full prompt graph, with exact prefix guards."""
from pathlib import Path
src=Path('server29.cpp').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
sub('bool build64=false,terminal=true;', 'bool build64=false,terminal=true;\n            int pending=-1; bool first=true;')
sub('bool save(llama_context *ctx,int id,size_t n){','bool prepare(size_t n){')
sub('''                    if(n!=bytes.size())return false;
                    valid=llama_state_seq_get_data_ext(ctx,bytes.data(),n,id,LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)==n;
                    return valid;''','''                    return n==bytes.size() && pinned;''')
sub('        static thread_local Side27 side;',r'''        static thread_local Side27 side;
        using begin_t=bool (*)(uint8_t *,const uint8_t *,int,int);
        using finish_t=bool (*)();
        static auto begin30=(begin_t)dlsym(RTLD_DEFAULT,"phase30_begin");
        static auto finish30=(finish_t)dlsym(RTLD_DEFAULT,"phase30_finish");
        // The last four inputs do not read our private point. Submit them
        // before polling the copy queue. A replacement task must drain first.
        if(side.pending>=0 && side.first && slots.size()==1 && slots[0].task &&
           side.context==ctx_tgt && slots[0].task->id==side.task &&
           slots[0].prompt.n_tokens()==side.base+124){
            side.first=false;
        }else if(side.pending>=0){
            auto &pt=side.point[side.pending];
            const bool complete=finish30();
            pt.valid=complete && !side.owner.expired() && side.context==ctx_tgt;
            if(pt.valid){
                trace30(pt.bytes.data(),pt.bytes.size());
                fprintf(stderr,"P27 saved=%d base=%d pinned=1\n",32*(1+side.pending),side.base);
            }else fprintf(stderr,"P30 discarded incomplete snapshot\n");
            side.pending=-1;
        }''')
sub('''                            if(side.task==slot.task->id && side.context==ctx_tgt &&
                               (slot.prompt.n_tokens()==side.base+32 || (side.build64 && slot.prompt.n_tokens()==side.base+64)))break;
''','')
i=src.index('                        if(planned && delta>0){')
j=src.index('                        }else if (restored22',i)
src=src[:i]+'''                        // Everything up to the final four tokens stays in one graph.
                        // A missing hook or an unsupported shape simply leaves the point invalid.
                        if(planned && delta==side.skip && (delta==0 || side.build64) &&
                           n_tokens_cur==124-delta && side.pending<0 && begin30 && finish30){
                            const int index=delta/32;
                            auto &pt=side.point[index];
                            const auto &base=slot.prompt.checkpoints.back()->data_tgt;
                            if(base.size()==52691548 && pt.prepare(base.size())){
                                pt.ids.clear();
                                for(int j=0;j<delta+32;++j)pt.ids.push_back(input_tokens[side.base+j]);
                                if(begin30(pt.bytes.data(),base.data(),side.base,delta)){side.pending=index;side.first=true;}
                            }
                        }
                        if(planned && delta>0){
                            // The live base stays in the server deque.
'''+src[j:]
Path('server30.cpp').write_text('#include "state30.h"\n'+src)
