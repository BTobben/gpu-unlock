#include "speculative.h"
#include <cassert>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <memory>
#include <cstdint>
#include <cstring>
using T=llama_token;
using Vec=llama_tokens;
struct Entry14 { uint64_t key;int32_t id;float score; };
static_assert(sizeof(Entry14)==16);
static std::unique_ptr<Entry14[]> table;
static int proposed=0,accepted=0;
static double hits,tries;
void common_speculative_begin(common_speculative *,llama_seq_id seq,const Vec &){
    assert(seq==0);hits=2;tries=8;
}
void common_speculative_draft(common_speculative *s){
    auto &d=common_speculative_get_draft_params(s,0);
    if(!d.drafting)return;
    d.drafting=false;
    if(!table||!d.prompt||!d.result||d.temp>0)return;
    auto &a=*d.prompt;
    d.result->clear();
    int limit=d.n_max<0?2:std::min(d.n_max,2);
    // Keep batches inside a 256-position KV allocation window.
    limit=std::min(limit,255-int(a.size()%256));
    T recent[3]={d.id_last,-1,-1};
    for(int i=1;i<=2&&int(a.size())>=i;i++)recent[i]=a[a.size()-i];
    double joint=1;
    for(int j=0;j<limit;j++){
        int id=-1;float score=0;uint64_t key=1;
        for(int i=0;i<3 && recent[i]>=0;i++){
            key=key<<18|uint64_t(recent[i]);
            auto &e=table[(key*11400714819323198485ULL)>>48];
            if(e.key==key && e.score>score){id=e.id;score=e.score;}
        }
        // If a complete three-token prefix occurs earlier in this request,
        // favour a repeated continuation on which all earlier matches agree.
        int vote=-1,count=0;
        for(int i=int(a.size())-1;i>=std::max(3,int(a.size())-1024);--i){
            if(a[i-1]!=recent[0]||a[i-2]!=recent[1]||a[i-3]!=recent[2])continue;
            if(vote>=0 && vote!=a[i]){count=0;break;}
            vote=a[i];count++;
        }
        if(count>0 && score<.65f){id=vote;score=count>=2?.91f:.65f;}
        joint*=score;
        if(id<0 || joint<(j?.64:std::clamp(.64-.60*(hits/tries),.28,.58)))break;
        d.result->push_back(id);recent[2]=recent[1];recent[1]=recent[0];recent[0]=id;
    }
    proposed+=d.result->size();
}
void common_speculative_accept(common_speculative *,llama_seq_id seq,uint16_t n){
    assert(seq==0);accepted+=n;hits=.94*hits+(n>0);tries=.94*tries+1;
}
int llama_server(int,char**);
int main(int argc,char **argv){
    if(auto path=getenv("MICRO14")){
        FILE*f=fopen(path,"rb");if(!f)return 2;
        table.reset(new Entry14[65536]);
        if(fread(table.get(),16,65536,f)!=65536 || fgetc(f)!=EOF)return 2;
        fclose(f);
        for(int i=0;i<65536;i++)if(table[i].id<0||table[i].id>=151643)return 2;
    }
    int rc=llama_server(argc,argv);
    fprintf(stderr,"P15 micro=%d proposed=%d accepted=%d\n",int(bool(table)),proposed,accepted);
    return rc;
}
