"""One exact text prefix. b13525 unicode_split_qwen35 always isolates ASCII digits."""
from pathlib import Path
src=Path('bpe22.cpp').read_text()
i=src.index('struct llm_tokenizer_bpe_session {')
key='    virtual void tokenize(const std::string & text, std::vector<llama_token> & output) {'
a=src.index(key,i)+len(key)
part=r'''
        if(vocab.get_pre_type()!=LLAMA_VOCAB_PRE_TYPE_QWEN35 || text.size()<4096 ||
           text.size()>131072 || vocab.get_metaspace_prepend_scheme()==LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS){
            return tokenize23_part(text,output);
        }
        // No regular-expression token spans a decimal digit. Cut only
        // after a digit, on the ordinary-text side of special-token parsing.
        struct Prefix23 {
            std::mutex mutex;
            const llama_vocab *owner=nullptr;
            std::string bytes;
            std::vector<llama_token> ids;
            long hits=0,misses=0;
            ~Prefix23(){fprintf(stderr,"P23 text hits=%ld misses=%ld\n",hits,misses);}
        };
        static Prefix23 cache;
        std::lock_guard<std::mutex> lock(cache.mutex);
        if(cache.owner==&vocab && !cache.bytes.empty() &&
           text.compare(0,cache.bytes.size(),cache.bytes)==0){
            ++cache.hits;
            output.insert(output.end(),cache.ids.begin(),cache.ids.end());
            if(text.size()>cache.bytes.size())tokenize23_part(text.substr(cache.bytes.size()),output);
            return;
        }
        ++cache.misses;
        auto at=text.find_last_of("0123456789",text.size()-512);
        if(at==std::string::npos || at<2048)return tokenize23_part(text,output);
        auto prefix=text.substr(0,at+1);
        std::vector<llama_token> ids;
        tokenize23_part(prefix,ids);
        output.insert(output.end(),ids.begin(),ids.end());
        tokenize23_part(text.substr(at+1),output);
        cache.owner=&vocab;
        cache.ids.swap(ids);
        cache.bytes.swap(prefix);
    }
    void tokenize23_part(const std::string & text, std::vector<llama_token> & output) {'''
Path('bpe23.cpp').write_text(src[:a]+part+src[a:])
