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
#include "lookahead13.h"
#include "focus.h"
#include "draft13.h"
void setRanks12(const Rank12 &);

// One local server slot, one target model. Indexes contain only corpus counts.
namespace {
const char *names[]={"nl","en","de","fr","es"};
const int sizes[]={745015,230969,463250,522429,640140};
std::unique_ptr<Steady> index10[5];
// The first candidate and prefix extensions have different incremental
// verification costs. Re-estimate prefix survival independently per request.
double success[3],attempts[3];
size_t base13=0,next13=0;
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
    assert(seq==0);report();draft13.report();draft13.begin(a.size());
    const char* mode12=getenv("PASCAL_ATTN12");
    if(mode12 && !strcmp(mode12,"focus")){
        assert(a.size()<=16640);
        setRanks12(rank12(a.data(),int(a.size())));
        fprintf(stderr,"P12 ranks updated n=%zu\n",a.size());
    }
    for(int i=0;i<3;i++){success[i]=i?2.:3.;attempts[i]=i?4.:10.;}
    base13=a.size();next13=12;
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
    if(draft13.ctx){
        d.result->clear();
        draft13.propose(p,d.id_last,d.n_max<0?3:std::min(3,d.n_max),*d.result,success,attempts);
        previous=d.result->size();proposed+=previous;
        return;
    }
    Vec a(p.end()-std::min<size_t>(p.size(),512),p.end());
    a.push_back(d.id_last);Vec block{d.id_last};
    // A weak guess requires an extra full scan of the KV cache. At long
    // context, verify only when the estimated benefit covers that cost.
    double minimum=0;
    bool adaptive=getenv("PASCAL_GATE") && p.size()>=8191;
    double extension=.47;
    if(adaptive){
        const char *att=getenv("PASCAL_ATTN12");
        // Estimate the cost of the extra query in terms of a target decode.
        const double fraction=att&&!strcmp(att,"fast")?.35:att&&(!strcmp(att,"balanced")||!strcmp(att,"focus"))?.70:1.;
        const double cost=.065+.16*fraction*std::min(1.,p.size()/16384.);
        double rate=success[0]/attempts[0];
        minimum=std::clamp(cost + .36*(cost-rate),.045,.34);
        extension=std::clamp(.47+.25*(.5-success[1]/attempts[1]),.34,.62);
    }
    if(draft13.mode && !strcmp(draft13.mode,"index")){
        const size_t generated=p.size()>=base13?p.size()-base13+1:0;
        if(forced<0 && generated>=next13){
            Vec recent(a.end()-std::min<size_t>(generated,64),a.end());
            int code=detect(recent);
            if(code!=lang){
                fprintf(stderr,"P13 language %s->%s generated=%zu\n",names[lang],names[code],generated);
                lang=code;auto &g=*index10[lang];g.recent=.35;g.local=g.external=0;
            }
            next13=generated+24;
        }
        lookahead13(*index10[lang],a,block,d.n_max<0?3:std::min(3,d.n_max),minimum,extension*.80);
    }else index10[lang]->propose(a,block,d.n_max<0?3:std::min(3,d.n_max),minimum,extension);
    d.result->assign(block.begin()+1,block.end());
    previous=d.result->size();proposed+=previous;
}
void common_speculative_accept(common_speculative *,llama_seq_id seq,uint16_t n){
    assert(seq==0&&lang>=0&&n<=previous);
    if(draft13.ctx)draft13.hist[n]++;
    for(int i=0;i<previous && i<=n;i++){
        attempts[i]=.94*attempts[i]+1;success[i]=.94*success[i]+(i<n);
    }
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
    int rc=llama_server(argc,argv);report();draft13.report();draft13.close();return rc;
}
