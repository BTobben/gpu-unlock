"""Signal a restored, still-live checkpoint to the attention cache."""
from pathlib import Path
src=Path('server23.cpp').read_text()
a='        const common_prompt_checkpoint * restored22 = nullptr;'
b='                            fprintf(stderr,"P22 reused checkpoint='
assert src.count(a)==src.count(b)==1
src='#include <dlfcn.h>\n'+src.replace(a,a+'''
        using notify24_t = void (*)(uint64_t,int,int);
        static auto notify24=(notify24_t)dlsym(RTLD_DEFAULT,"phase24_begin");
        if(notify24)notify24(0,0,0);
''').replace(b,r'''                            if(notify24 && n_tokens_cur==124 && n_tokens_prev==0 &&
                               slot.task->n_tokens()==n_tokens_start+128 &&
                               (n_tokens_start==8064 || n_tokens_start==16256)){
                                // Weak ownership prevents false hits when a checkpoint is recycled.
                                static thread_local std::weak_ptr<const common_prompt_checkpoint> owner;
                                static thread_local std::vector<llama_token> ids;
                                static thread_local uint64_t generation=0;
                                auto snap=slot.prompt.checkpoints.back();
                                if(owner.lock()!=snap){
                                    owner=snap;
                                    ++generation;
                                    ids.clear();
                                }
                                int common=0;
                                while(common<(int)ids.size() && ids[common]==input_tokens[n_tokens_start+common])++common;
                                ids.clear();
                                for(int i=0;i<64;i++)ids.push_back(input_tokens[n_tokens_start+i]);
                                notify24(generation,n_tokens_start,common);
                                fprintf(stderr,"P24 checkpoint=%lld generation=%llu common=%d\n",
                                        (long long)n_tokens_start,(unsigned long long)generation,common);
                            }
'''+b)
Path('server24.cpp').write_text(src)
