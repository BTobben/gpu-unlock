#include "speculative.h"
#include <cassert>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <immintrin.h>
using T=llama_token;
using Vec=llama_tokens;
#include "draft16.h"
#include "plan17.h"

static double hits,tries;
static int previous;
void common_speculative_begin(common_speculative *,llama_seq_id seq,const Vec &prompt){
    assert(seq==0);
    hits=3;tries=6;previous=0;
    draft.begin(prompt.size());
}
void common_speculative_draft(common_speculative *s){
    auto &d=common_speculative_get_draft_params(s,0);
    if(!d.drafting)return;
    d.drafting=false;
    if(!d.prompt||!d.result)return;
    d.result->clear();
    if(d.temp>0)return;
    int limit=d.n_max<0?2:std::min(d.n_max,2);
    // Keep the entire check within one 256-token KV allocation window.
    limit=std::min(limit,255-int(d.prompt->size()%256));
    draft.propose(*d.prompt,d.id_last,limit,*d.result,hits/tries);
    previous=d.result->size();
}
void common_speculative_accept(common_speculative *,llama_seq_id seq,uint16_t n){
    assert(seq==0 && n<=previous);
    if(previous){
        draft.hist[n]++;
        hits=.94*hits+(n>0);tries=.94*tries+1;
    }
    previous=0;
}
int llama_server(int,char**);
int main(int argc,char **argv){
    fprintf(stderr,"P17 modes=%d,%d,%d\n",profile17(1),profile17(2),profile17(3));
    auto m=draft.mode;
    if(!m && !getenv("MICRO14") && !getenv("PASCAL_DRAFT16"))return llama_server(argc,argv);
    if(!m || (strcmp(m,"neural")&&strcmp(m,"single")&&strcmp(m,"adaptive"))
         || !getenv("MICRO14") || !getenv("PASCAL_DRAFT16"))return 2;
    int rc=llama_server(argc,argv);
    draft.report();draft.close();
    return rc;
}
