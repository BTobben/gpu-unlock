"""Generate the branch scheduler from the finer checkpoint control."""
from pathlib import Path
src=Path('server40core.cpp').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
sub('struct server_context_impl {','#include "branch40.h"\nstruct server_context_impl {')
sub('static thread_local Side27 side;', 'static thread_local Side27 side;\n        static thread_local Branch40 branch;')
sub('for(int i=count31-1;i>=0;--i){',r'''if(shared>=0 && slot.lora.empty() &&
                                           branch.restore(ctx_tgt,reuse.ckpt,slot.task->tokens,slot.task->id)){
                                            slot.prompt.tokens.keep_first(side.base);
                                            for(int j=0;j<Branch40::rows;++j)
                                                slot.prompt.tokens.push_back(slot.task->tokens[side.base+j]);
                                            reuse.n_past+=Branch40::rows;
                                            reuse.pos_next+=Branch40::rows;
                                            side.skip=Branch40::rows;
                                            loaded25=true;
                                        }else for(int i=count31-1;i>=0;--i){''')
sub('if(planned && delta>0){',r'''if(planned && delta==Branch40::rows && n_tokens_cur==4 &&
                           branch.task==slot.task->id && branch.hit){
                            // The identical, immutable partial checkpoint is already in RAM.
                            auto &q=slot.prompt.checkpoints;
                            while(q.size()>=3)q.pop_front();
                            q.push_back(std::move(branch.hit));
                            fprintf(stderr,"P40 reused end=%lld\n",(long long)n_tokens_start);
                        }else if(planned && delta>0){''')
sub('if(!planned && n_tokens_cur==124)capture31(0);',r'''if(!planned && n_tokens_cur==124)capture31(0);
                            if(side.task==slot.task->id && side.context==ctx_tgt && slot.id==0 &&
                               slot.lora.empty() && delta==Branch40::rows && n_tokens_cur==4 &&
                               n_tokens_prev==0 && slot.task->n_tokens()==side.base+128 &&
                               pos_max+1==n_tokens_start && !slot.prompt.checkpoints.empty())
                                branch.save(ctx_tgt,side.owner.lock(),slot.prompt.checkpoints.back(),input_tokens);''')
Path('server40.cpp').write_text(src)
