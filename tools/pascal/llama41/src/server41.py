"""Grant a one-use ticket for the final four inputs of an owned partial state."""
from pathlib import Path
src=Path('server40.cpp').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
sub('static thread_local Branch40 branch;', r'''static thread_local Branch40 branch;
        using Arm41=void (*)(const std::shared_ptr<const void>&,const int32_t*,int);
        static auto arm41=(Arm41)dlsym(RTLD_DEFAULT,"phase41_arm");
        if(arm41)arm41({},nullptr,0);''')
sub('''                        restored22=nullptr;
                    }
                }

                if (!slot_batched)''', r'''                        if(arm41 && side.task==slot.task->id && side.context==ctx_tgt &&
                           slot.id==0 && !ctx_dft && slot.lora.empty() && n_tokens_prev==0 &&
                           n_tokens_cur==4 && delta==124 && pos_max+1==n_tokens_start &&
                           slot.task->n_tokens()==side.base+128 && !slot.prompt.checkpoints.empty()){
                            const auto &end=slot.prompt.checkpoints.back();
                            for(const auto &entry:branch.e){
                                if(!entry.end || entry.end!=end || entry.owner.expired() ||
                                   entry.owner.lock()!=side.owner.lock() || entry.ctx!=ctx_tgt ||
                                   end->n_tokens!=n_tokens_start)continue;
                                int32_t tail[4];
                                for(int j=0;j<4;j++)tail[j]=input_tokens[n_tokens_start+j];
                                arm41(end,tail,n_tokens_start);
                                break;
                            }
                        }
                        restored22=nullptr;
                    }
                }

                if (!slot_batched)''')
Path('server41.cpp').write_text(src)
