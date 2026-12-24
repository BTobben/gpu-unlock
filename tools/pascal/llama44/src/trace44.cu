// Laboratory instrumentation only. Observe actual matrix boundaries without
// a scheduler callback (a callback would change the graph fusion decisions).
#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "gated_delta_net.cuh"
#include "fattn.cuh"
#include <vector>
#include <map>
#include <string>
#include <cstring>
#include <cstdio>
#include <dlfcn.h>
namespace {
using namespace std;
struct Item {string key;size_t offset,width;int layer;};
struct Event {int pos=-1,idx=-1;unsigned a=0,b=0;long bad=0,all=0;};
vector<Item> items;
map<string,vector<unsigned>> refdata;
map<string,Event> changes;
vector<string> keys;
int pos=-1,cols=0,layer=-1,mode=0;
size_t used=0;
unsigned *scratch=nullptr;
constexpr size_t limit=32ull<<20;
void take(cudaStream_t st,const string &key,const void *ptr,size_t bytes,size_t stride){
    if(!ptr || bytes%4 || layer<0 || used+cols*bytes>limit)abort();
    items.push_back({to_string(layer)+"/"+key,used/4,bytes/4,layer});
    CUDA_CHECK(cudaMemcpy2DAsync((char*)scratch+used,bytes,ptr,stride,bytes,cols,cudaMemcpyDeviceToDevice,st));
    used+=cols*bytes;
}
}
extern "C" void trace44_begin(int p,int n,int m){
    if(!scratch)CUDA_CHECK(cudaMalloc(&scratch,limit));
    pos=p;cols=n;mode=m;used=0;items.clear();layer=-1;
    if(p==0){changes.clear();if(!mode){refdata.clear();keys.clear();}}
}
extern "C" void trace44_end(int depth,int last){
    vector<unsigned> all(used/4);
    CUDA_CHECK(cudaMemcpy(all.data(),scratch,used,cudaMemcpyDeviceToHost));
    if(layer!=31 || items.size()<200)abort();
    for(auto &i:items){
        if(!mode){
            auto &a=refdata[i.key];
            if(pos==0)keys.push_back(i.key);
            if(a.size()!=pos*i.width){fprintf(stderr,"duplicate %s\n",i.key.c_str());abort();}
            a.insert(a.end(),all.begin()+i.offset,all.begin()+i.offset+i.width);
        }else{
            if(!refdata.count(i.key))continue;
            auto &a=refdata.at(i.key);
            if(a.size()!=48*i.width)abort();
            auto &e=changes[i.key];
            auto x=a.data()+pos*i.width,y=all.data()+i.offset;
            e.all+=cols*i.width;
            if(memcmp(x,y,cols*i.width*4)==0)continue;
            for(size_t j=0;j<cols*i.width;j++)if(x[j]!=y[j]){
                if(e.pos<0){e.pos=pos+j/i.width;e.idx=j%i.width;e.a=x[j];e.b=y[j];}
                ++e.bad;
            }
        }
    }
    if(last && mode){
        int n=0;
        for(auto &key:keys){
            if(!changes.count(key))continue;
            auto e=changes[key];
            printf("%d,%d,%d,%d,%s,%d,%d,%08x,%08x,%ld,%ld\n",depth,mode,cols,n++,key.c_str(),e.pos,e.idx,e.a,e.b,e.bad,e.all);
        }
        fflush(stdout);
    }
    pos=-1;
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    int l=-1;
    if(pos<0 || x->ne[1]!=cols || ids || sscanf(w->name,"blk.%d.",&l)!=1)return ref(ctx,w,x,ids,y,f);
    layer=l;
    auto st=ctx.stream();
    string key=strrchr(w->name,'.')?string(strchr(w->name+4,'.')+1):string(w->name);
    auto a=ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    if(a){
        size_t bytes=sizeof(block_q8_1)*x->ne[0]/32;
        take(st,key+".q8",a,bytes,bytes);
    }else if(x->type==GGML_TYPE_F32)take(st,key+".in",x->data,4*x->ne[0],x->nb[1]);
    ref(ctx,w,x,ids,y,f);
    if(y->type==GGML_TYPE_F32)take(st,key+(f?".fused":".out"),y->data,y->ne[0]*4,y->nb[1]);
}
using Cache=ggml_cuda_gated_delta_net_fused_cache;
using Pro=ggml_cuda_gated_delta_net_prologue;
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context &ctx,ggml_tensor *dst,Cache c,Pro p){
    static auto ref=(decltype(&ggml_cuda_op_gated_delta_net_prologue))dlsym(RTLD_NEXT,"_Z37ggml_cuda_op_gated_delta_net_prologueR25ggml_backend_cuda_contextP11ggml_tensor37ggml_cuda_gated_delta_net_fused_cache34ggml_cuda_gated_delta_net_prologue");
    ref(ctx,dst,c,p);
    if(pos>=0)take(ctx.stream(),"gdn",dst->data,4096*4,4096*4);
}
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=(decltype(&ggml_cuda_flash_attn_ext))dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor");
    if(pos>=0){
        auto q=dst->src[0], k=dst->src[1], v=dst->src[2];
        if(q->nb[2]!=1024 || k->nb[2]!=512 || v->nb[2]!=512 ||
           q->ne[1]!=cols || k->ne[1]!=v->ne[1] || (k->ne[1]!=8448 && k->ne[1]!=16640))abort();
        int at=k->ne[1]-256+pos;
        take(ctx.stream(),"Q",q->data,4096*4,q->nb[1]);
        take(ctx.stream(),"K",(char*)k->data+at*k->nb[1],1024*2,k->nb[1]);
        take(ctx.stream(),"V",(char*)v->data+at*v->nb[1],1024*2,v->nb[1]);
    }
    ref(ctx,dst);
    if(pos>=0)take(ctx.stream(),"attention",dst->data,4096*4,dst->nb[2]);
}
