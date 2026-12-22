"""Sampler-only profile for models with different top-k and EOS defaults."""
from pathlib import Path
src=Path('common33.cpp').read_text()
i=src.index('        // b13525: common_sampler_accept',src.index('void init_sampler23()'))
j=src.index('            int remaining=',i)
# b13525 common/sampling.cpp checks is_generated before accepting grammar
# and budget state. Top-k, logit biases and EOS filtering have no accepted-
# token history. Do not truncate DRY, active penalties or custom chains.
src=src[:i]+r'''        if(!p.backend_sampling && p.samplers==defaults && p.temp==0.f &&
           p.mirostat==0 && p.n_probs==0 &&
           p.penalty_repeat==1 && p.penalty_freq==0 && p.penalty_present==0 &&
           p.dry_multiplier==0 && !p.grammar_lazy && common_grammar_value(p.grammar).empty() &&
           p.n_prev>=0 && p.penalty_last_n>=0){
'''+src[j:]
i=src.index('        int first23=0;',src.index('void init_sampler23()'))
j=src.index('        for(int i=first23;',i)
src=src[:j]+r'''        if(prompt.tokens.size()>=8192){
            fprintf(stderr,"P33 sampler k=%d defaults=%d backend=%d fast=%d\n",
                    p.top_k,int(p.samplers==defaults),int(p.backend_sampling),int(first23>0));
        }
'''+src[j:]
Path('portable33.cpp').write_text(src)
