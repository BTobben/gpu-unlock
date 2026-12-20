"""Generate a local override from the pinned b13525 translation unit, export one function."""
from pathlib import Path
src=Path('llama/common/sampling.cpp').read_text()
needle='            cur.resize(n_vocab);'
assert src.count(needle)==1
gate="""            // Only the stock chain with no transformations before top-k.
            static const auto defaults=common_params_sampling().samplers;
            int32_t blocked=0;
            llama_vocab_get_suppress_tokens(vocab,&blocked);
            llama_token_data picks[41];
            if (!grmr && !rbudget && !blocked && !params.backend_sampling &&
                params.temp==0 && params.n_probs==0 && params.mirostat==0 &&
                params.samplers==defaults && params.top_k==40 && !params.ignore_eos &&
                params.penalty_repeat==1 && params.penalty_freq==0 && params.penalty_present==0 &&
                params.dry_multiplier==0 && params.top_n_sigma<0 && params.logit_bias.empty() &&
                (n_vocab==248320 || n_vocab==262144) && exact40(logits,n_vocab,picks)) {
                cur.assign(picks,picks+40);
                cur_p={cur.data(),cur.size(),-1,true};
                ++top20.fast;
                return;
            }
            ++top20.full;
"""
prefix='''#include "top20.h"
#include <cstdio>
namespace {
struct Top20 {
    long fast=0,full=0;
    ~Top20(){fprintf(stderr,"P20 shortlist fast=%ld full=%ld\\n",fast,full);}
};
thread_local Top20 top20;
}
'''
Path('pick20.cpp').write_text(prefix+src.replace(needle,gate+needle))
