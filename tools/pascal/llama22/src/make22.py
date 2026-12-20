"""Generate phase-22 variants from the original phase-21 sources at build time."""
from pathlib import Path
src=Path(__file__).resolve().parent
def replace(t,old,new):
    assert t.count(old)==1,old
    return t.replace(old,new)
t=(src/'pascal9.cu').read_text()
t=replace(t,'#include "stripe.cuh"','#include "stripe.cuh"\n#include "stripe22.cuh"\n#include "head20.cuh"\n#include "launch22.cuh"')
t=t.replace('stripe14<','stripe22<')
t=replace(t,'    bool inside=false;', '''    bool inside=false,allow_head=false;
    long kept=0;
    // The pinned 9B output is not tied to token_embd. Keep it packed
    // across prompt graphs only if every consumer is a one-row MMVQ.
    bool head_ok(const ggml_cgraph *g) const {
        if(!g->uid || g->n_nodes<500)return false;
        for(int i=0;i<g->n_nodes;i++){
            const ggml_tensor *t=g->nodes[i];
            for(int j=0;j<GGML_MAX_SRC && t->src[j];j++){
                auto w=t->src[j];
                if(strcmp(w->name,"output.weight"))continue;
                if(j || t->op!=GGML_OP_MUL_MAT || w->type!=GGML_TYPE_Q6_K ||
                   w->ne[0]!=4096 || w->ne[1]!=248320 || t->ne[1]!=1 ||
                   !ggml_is_matrix(t) || !ggml_is_contiguous(t) ||
                   !t->src[1] || !ggml_is_contiguous(t->src[1]) || t->src[1]->type!=GGML_TYPE_F32)return false;
            }
        }
        return true;
    }''')
t=replace(t,'    ~State9(){fprintf','    ~State9(){fprintf(stderr,"P22 kept_head=%ld\\n",kept);fprintf')
t=replace(t,'        if(!s.live.empty()){','''        s.allow_head=s.head_ok(g);
        if(!s.live.empty()){''')
t=replace(t,'''            for(auto &e:s.live)e.second.reorder<true>(st);
            s.restores+=s.live.size();
            s.live.clear();''','''            for(auto it=s.live.begin();it!=s.live.end();){
                if(it->second.head && s.allow_head){++s.kept;++it;continue;}
                it->second.reorder<true>(st);
                ++s.restores;
                it=s.live.erase(it);
            }''')
t=replace(t,'if(!s.inside || (!head&&!q4)){','if((!s.inside && !(s.allow_head && head)) || (!head&&!q4)){')
t=replace(t,'    s.inside=false;\n    return status;','    s.inside=false;s.allow_head=false;\n    return status;')
# A graph replay with the same uid is a decode and s.inside still covers its head.
t=replace(t,'head20<1,2,2,true,true,16><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)w->data,a,k/32,out);','launch_head22<16>(w->data,a,k/32,out,rows,st);')
for k,g in ((128,2),(384,1)):
    t=replace(t,f'mat14<{k},1,{g},2,true><<<rows/{4*g},dim3(32,{g*2}),0,st>>>(p,a,{k},out,rows);',f'launch_mat22<{k}>(p,a,{k},out,rows,st);')
Path('q9phase22.cu').write_text(t)
t=(src/'pascal20.cu').read_text()
t=replace(t,'#include "head20.cuh"','#include "head20.cuh"\n#include "launch22.cuh"')
t=replace(t,'    constexpr int G=K>=192?1:2;\n    mat14<K,1,G,2,true><<<rows/(4*G),dim3(32,2*G),0,st>>>((const unsigned char*)w,x,pitch,y,rows);','    launch_mat22<K>((const unsigned char*)w,x,pitch,y,rows,st);')
t=replace(t,'head20<1,2,2,true,true><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)packed,a,pitch,out);','launch_head22<10>(packed,a,pitch,out,rows,st);')
Path('q4phase22.cu').write_text(t)
