#include "speculative.h"
#include <cassert>
#include <cmath>
#include <memory>
#include <algorithm>
#include <cstring>
using T = llama_token;
using Vec = llama_tokens;
#include "policy.h"
#include "steady.h"

// One local server slot, one target model. Indexes contain only corpus counts.
namespace {
const char *names[]={"nl","en","de","fr","es"};
const int sizes[]={745015,230969,463250,522429,640140};
std::unique_ptr<Steady> index10[5];
int lang=-1,forced=-1,previous=0,proposed=0,hits=0;
int detect(const Vec &a){
    if(forced>=0)return forced;
    double best=-1;int winner=0;
    for(int j=0;j<5;j++){
        double score=0;
        for(int i=std::max(0,int(a.size())-80);i<int(a.size());i++){
            uint64_t k=1;
            for(int n=1;n<=3&&n<=i+1;n++){
                k=(k<<18)|uint64_t(a[i+1-n]);
                auto &dict=index10[j]->table;
                auto it=dict.find(k);if(it==dict.end())break;
                score+=n*std::log1p(it->second.total*400000.0/sizes[j]);
            }
        }
        if(score>best){best=score;winner=j;}
    }
    return winner;
}
void report(){
    if(lang>=0)fprintf(stderr,"P10 lang=%s proposed=%d accepted=%d\n",names[lang],proposed,hits);
}
}
void common_speculative_begin(common_speculative *,llama_seq_id seq,const Vec &a){
    assert(seq==0);report();
    lang=detect(a);previous=proposed=hits=0;
    auto &g=*index10[lang];g.recent=.35;g.local=g.external=0;
    fprintf(stderr,"P10 begin lang=%s prompt=%zu\n",names[lang],a.size());
}
void common_speculative_draft(common_speculative *s){
    auto &d=common_speculative_get_draft_params(s,0);
    if(!d.drafting)return;
    d.drafting=false;previous=0;
    if(!d.prompt||!d.result||d.temp>0||lang<0)return;
    auto &p=*d.prompt;
    Vec a(p.end()-std::min<size_t>(p.size(),512),p.end());
    a.push_back(d.id_last);Vec block{d.id_last};
    // A weak guess requires an extra full scan of the KV cache. At long
    // context, verify only when the estimated benefit covers that cost.
    double minimum=0;
    if(getenv("PASCAL_GATE"))minimum=p.size()>=12288?.22:p.size()>=8191?.15:0;
    index10[lang]->propose(a,block,d.n_max<0?3:std::min(3,d.n_max),minimum);
    d.result->assign(block.begin()+1,block.end());
    previous=d.result->size();proposed+=previous;
}
void common_speculative_accept(common_speculative *,llama_seq_id seq,uint16_t n){
    assert(seq==0&&lang>=0&&n<=previous);
    index10[lang]->update(n,previous);hits+=n;previous=0;
}
int llama_server(int,char**);
int main(int argc,char **argv){
    const char* forced_name=getenv("PASCAL_LANGUAGE");
    for(int i=0;i<5;i++){
        if(forced_name&&!strcmp(forced_name,names[i]))forced=i;
        index10[i]=std::make_unique<Steady>((std::string(names[i])+".idx").c_str());
    }
    if(forced_name&&strcmp(forced_name,"auto")&&forced<0)return 2;
    int rc=llama_server(argc,argv);report();return rc;
}
