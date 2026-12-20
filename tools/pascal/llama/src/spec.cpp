#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
using T=llama_token;
using Vec=std::vector<T>;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
#include "policy.h"
struct Net {
    llama_model *m;
    llama_context *c;
    const llama_vocab *v;
    int n,pos=0;
    Net(const char*path){
        auto mp=llama_model_default_params();mp.n_gpu_layers=99;
        m=llama_model_load_from_file(path,mp);assert(m);
        v=llama_model_get_vocab(m);n=llama_vocab_n_tokens(v);
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=128;cp.n_ubatch=128;
        cp.n_threads=cp.n_threads_batch=8;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        c=llama_init_from_model(m,cp);assert(c);
    }
    ~Net(){llama_free(c);llama_model_free(m);}
    Vec tokenize(std::string s){
        Vec a(1024);
        int len=llama_tokenize(v,s.data(),s.size(),a.data(),a.size(),false,true);
        assert(len>=8&&len<768);a.resize(len);return a;
    }
    void eval(T *p,int count,bool all=false){
        assert(count>0&&count<=128);
        auto b=llama_batch_get_one(p,count);
        int8_t flags[128];if(all){std::fill_n(flags,count,1);b.logits=flags;}
        int e=llama_decode(c,b);assert(e==0);llama_synchronize(c);pos+=count;
        assert(llama_memory_seq_pos_max(llama_get_memory(c),0)==pos-1);
    }
    T top(int row=-1){
        float *a=llama_get_logits_ith(c,row);assert(a);
        // AVX-friendly scan with deterministic first-index tie breaking.
        float maxima[8];std::copy_n(a,8,maxima);
        for(int i=8;i<n-7;i+=8)
            for(int j=0;j<8;j++)maxima[j]=a[i+j]>maxima[j]?a[i+j]:maxima[j];
        float mx=*std::max_element(maxima,maxima+8);
        for(int i=n-n%8;i<n;i++)mx=std::max(mx,a[i]);
        int best=std::find(a,a+n,mx)-a;assert(best<n);
        assert(std::isfinite(a[best]));return best;
    }
    void trim(int keep){
        if(pos<=keep)return;
        auto mem=llama_get_memory(c);bool ok=llama_memory_seq_rm(mem,0,keep,-1);
        assert(ok&&llama_memory_seq_pos_max(mem,0)==keep-1);pos=keep;
    }
    void warm(Vec &a){
        eval(a.data(),7);eval(a.data()+7,1);
        llama_memory_clear(llama_get_memory(c),true);pos=0;
        llama_synchronize(c);
    }
    void prompt(Vec &a){
        for(int i=0;i<int(a.size());i+=128)eval(a.data()+i,std::min<int>(128,a.size()-i));
    }
};
// Search only previously seen token IDs. Never read beyond the current suffix.
Vec lookup(const Vec &a,int k){
    int n=a.size();
    for(int len=std::min(n-1,16);len>=2;--len)
        for(int i=n-len-1;i>=0;--i)
            if(std::equal(a.end()-len,a.end(),a.begin()+i))
                return Vec(a.begin()+i+len,a.begin()+std::min(n,i+len+k));
    return {};
}
int main(int argc,char **argv){
    assert(argc==6);
    ggml_backend_load_all();llama_backend_init();
    {
    Net t(argv[1]);std::string mode(argv[2]);
    int k=atoi(argv[3]),cap=atoi(argv[4]);assert(k>=0&&k<=3&&cap>1&&cap<=240);
    std::ifstream in(argv[5]);std::string text((std::istreambuf_iterator<char>(in)),{});
    Vec a=t.tokenize(text);const int pre=a.size();
    std::unique_ptr<Net> d;
    if(k&&mode!="lookup"){
        d=std::make_unique<Net>(argv[2]);assert(d->tokenize(text)==a);
        for(int i=0;i<std::min(d->n,t.n);i++){
            auto x=llama_vocab_get_text(d->v,i),y=llama_vocab_get_text(t.v,i);
            if(x&&y&&strcmp(x,y)!=0 && i<151643)abort();
        }
        d->warm(a);
    }
    t.warm(a);
    if(getenv("PASCAL_EVENTS")){
        assert(pre>=9);
        t.eval(a.data(),2,true);t.eval(a.data()+2,3,true);t.eval(a.data()+5,4,true);
        puts("timings complete");return 0;
    }
    char algo=getenv("PASCAL_ALGO")?*getenv("PASCAL_ALGO"):'d';
    Policy policy(algo);
    if(getenv("PASCAL_FIX")){
        // Timed, controlled batched evaluation of identical, previously fixed IDs.
        // Never used to propose tokens or measure production generation.
        assert(pre>=40);
        for(int b=1;b<=4;b++){
            llama_memory_clear(llama_get_memory(t.c),true);t.pos=0;
            t.eval(a.data(),b,true);
            for(int rep=0;rep<12;rep++){
                auto tic=Clock::now();
                t.eval(a.data()+(rep*b)%(pre-b),b,true);
                double ms=1000*elapsed(tic);
                unsigned long long hash=14695981039346656037ull;
                for(int r=0;r<b;r++){
                    auto z=llama_get_logits_ith(t.c,r);
                    for(int i=0;i<t.n;i++){
                        assert(std::isfinite(z[i]));unsigned bits;memcpy(&bits,&z[i],4);
                        hash=(hash^bits)*1099511628211ull;
                    }
                }
                printf("%d,%d,%.6f,%016llx\n",b,rep,ms,hash);
            }
        }
        return 0;
    }
    auto start=Clock::now();
    if(d)d->prompt(a);
    t.prompt(a);a.push_back(t.top());
    double ttft=elapsed(start),draft_s=0,verify_s=0;
    int proposed=0,accepted=0,steps=0,rollbacks=0,dcalls=0;
    auto gen=Clock::now();
    while(int(a.size())-pre<cap&&!llama_vocab_is_eog(t.v,a.back())){
        int old=a.size()-1;assert(t.pos==old);
        int maxk=std::min(k,cap-(old+1-pre)-1);
        auto tic=Clock::now();Vec block{a.back()};
        bool adaptive=algo=='a'||algo=='c'||algo=='l';
        bool used=false;
        if(adaptive && maxk){
            Match m=match9(a);int count=policy.width(m,maxk);
            if(count)policy.copy(a,block,m,count);
        }
        bool allow=d&&block.size()==1&&maxk;
        if(adaptive&&allow&&policy.cool>0){--policy.cool;policy.skips++;allow=false;}
        if(allow){
            int budget=adaptive?1:maxk;
            if(algo=='c'&&policy.recent>=.72)budget=std::min(2,maxk);
            for(int j=0;j<budget;++j){
                int end=old+block.size();
                Vec b;
                for(int i=d->pos;i<end;i++){
                    T id=i<old?a[i]:block[i-old];
                    assert(id>=0&&id<d->n&&!strcmp(llama_vocab_get_text(d->v,id),llama_vocab_get_text(t.v,id)));
                    b.push_back(id);
                }
                for(int off=0;off<int(b.size());off+=128){
                    d->eval(b.data()+off,std::min<int>(128,b.size()-off));++dcalls;
                }
                T z=d->top();
                if(z>=t.n||strcmp(llama_vocab_get_text(d->v,z),llama_vocab_get_text(t.v,z))||llama_vocab_is_eog(t.v,z))break;
                block.push_back(z);used=true;policy.model++;
                if(adaptive&&int(block.size())<=maxk){
                    Vec temp=a;temp.insert(temp.end(),block.begin()+1,block.end());
                    Match m=match9(temp);
                    int left=maxk+1-block.size();
                    int w=policy.width(m,left,true);
                    if(w){policy.copy(temp,block,m,w);break;}
                }
            }
        }else if(!adaptive&&maxk&&!d){
            auto next=lookup(a,maxk);block.insert(block.end(),next.begin(),next.end());
        }
        assert(int(block.size())<=maxk+1);
        policy.by[block.size()-1]++;
        int before=accepted;
        draft_s+=elapsed(tic);proposed+=block.size()-1;
        tic=Clock::now();t.eval(block.data(),block.size(),true);++steps;
        for(int j=0;j<int(block.size());j++){
            T z=t.top(j);a.push_back(z);
            if(j+1==int(block.size())||z!=block[j+1]||llama_vocab_is_eog(t.v,z))break;
            accepted++;
        }
        policy.observe(accepted-before,used);
        int keep=a.size()-1;if(t.pos>keep)rollbacks++;
        t.trim(keep);if(d)d->trim(keep);
        verify_s+=elapsed(tic);
    }
    double sec=elapsed(gen);
    int stop=llama_vocab_is_eog(t.v,a.back()),emitted=int(a.size())-pre-stop;
    assert(emitted>1&&emitted+stop-1==steps+accepted);
    printf("{\"prompt_tokens\":%d,\"tokens\":%d,\"eog\":%d,\"k\":%d,\"steps\":%d,\"draft_calls\":%d,\"rollbacks\":%d,\"proposed\":%d,\"accepted\":%d,",pre,emitted,stop,k,steps,dcalls,rollbacks,proposed,accepted);
    printf("\"widths\":[%d,%d,%d,%d],\"from_history\":%d,\"from_draft\":%d,\"cooldown_steps\":%d,",policy.by[0],policy.by[1],policy.by[2],policy.by[3],policy.ngram,policy.model,policy.skips);
    printf("\"prefill_s\":%.8f,\"generation_s\":%.8f,\"draft_s\":%.8f,\"verify_s\":%.8f,\"tps\":%.6f,\"total_tps\":%.6f,\"ids\":[",ttft,sec,draft_s,verify_s,(emitted-1)/sec,emitted/(ttft+sec));
    for(int j=pre;j<int(a.size());j++)printf("%s%d",j==pre?"":",",a[j]);
    printf("],\"text\":\"");
    for(int j=pre;j<pre+emitted;j++){
        char buf[1024];int len=llama_token_to_piece(t.v,a[j],buf,sizeof buf,0,false);assert(len>=0);
        for(int z=0;z<len;z++){
            unsigned char b=buf[z];
            if(b<32)printf("\\u%04x",b);
            else {if(b=='"'||b=='\\')putchar('\\');putchar(b);}
        }
    }
    puts("\"}");
    }
    llama_backend_free();
}
