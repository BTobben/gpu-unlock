"""b13525 only. Cache exact BPE output per already split word, never a partial UTF-8 prefix."""
from pathlib import Path
s=Path('llama/src/llama-vocab.cpp').read_text()
i=s.index('struct llm_tokenizer_bpe_session {')
a=s.index('        for (const auto & word : word_collection) {',i)
b=s.index('            // add the finished tokens',a)
c=s.index('        symbols = symbols_final;',b)
d=s.index('\n    }\n\nprivate:',c)
original=s[a:d]
# Unchanged ggml merge and byte-fallback code on each miss. Finish the
# native output traversal for one word before moving on to the next.
body=s[a:b].split('\n',1)[1]
finish=s[b:c].rstrip().removesuffix('}').rstrip()
output=s[c:d]
patch=r'''
        if (tok_pre==LLAMA_VOCAB_PRE_TYPE_QWEN35 || tok_pre==LLAMA_VOCAB_PRE_TYPE_QWEN2) {
            struct Cache22 {
                std::mutex mutex;
                const llama_vocab *owner=nullptr;
                std::unordered_map<std::string,std::vector<llama_token>> pieces;
                size_t used=0,miss=0;
                ~Cache22(){fprintf(stderr,"P22 tokenizer hits=%zu misses=%zu\n",used,miss);}
            };
            static Cache22 cache;
            std::lock_guard<std::mutex> lock(cache.mutex);
            if(cache.owner!=&vocab){cache.pieces.clear();cache.owner=&vocab;}
            for(const auto &word:word_collection){
                auto it=cache.pieces.find(word);
                if(it!=cache.pieces.end()){
                    output.insert(output.end(),it->second.begin(),it->second.end());
                    ++cache.used;
                    continue;
                }
                ++cache.miss;
                size_t start=output.size();
                final_prev_index=-1;
                symbols_final.clear();
''' +body+finish+'\n'+output+r'''
                if (word.size()<=64 && cache.pieces.size()<32768)
                    cache.pieces.emplace(word,std::vector<llama_token>(output.begin()+start,output.end()));
            }
            return;
        }
'''
s='#include <mutex>\n'+s[:a]+patch+s[a:]
Path('bpe22.cpp').write_text(s)
