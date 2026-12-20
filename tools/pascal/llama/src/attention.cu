#include "fattn.cuh"
#include "reuse.cuh"
#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
// Internal API of llama.cpp b13525. Keep the vendor path for prefill and
// every unrecognized shape, tensor format, mask and attention variant.
void setRanks12(const Rank12 &table){
    // One slot. The synchronous update also applies to captured CUDA graphs.
    CUDA_CHECK(cudaMemcpyToSymbol(deviceRanks12,&table,sizeof(table)));
}
static int layer12(const ggml_tensor *k){
    auto *v=k->view_src?k->view_src:k;
    const char *tag=strstr(v->name,"_l");
    if(!tag)tag=strstr(k->name,"_l");
    if(!tag || tag[2]<'0' || tag[2]>'9')return -1;
    return atoi(tag+2);
}
struct GqaStats {
    int sparse=0;
    int active12[2][28]={};
    long scans12=0;

    int calls=0,hits=0;
    int mode=getenv("PASCAL_GQA")?atoi(getenv("PASCAL_GQA")):-1;
    int modes[2][3]={{1,6,6},{1,4,6}};
    int recipe[2][2][4]={};
    long used[2][2][4]={};
    GqaStats(){
        if(auto *p=getenv("PASCAL_ATTN12"))sparse=!strcmp(p,"focus")?3:!strcmp(p,"fast")?2:!strcmp(p,"balanced")?1:0;
        if(const char *p=getenv("PASCAL_REUSE")){
            FILE *f=fopen(p,"r");if(!f)abort();
            for(auto &kv:recipe)for(auto &depth:kv)for(auto &v:depth)
                if(fscanf(f,"%d",&v)!=1||v<0||v>13)abort();
            fclose(f);
        }
        if(const char *p=getenv("PASCAL_GQA_TABLE")){
            FILE *f=fopen(p,"r");if(!f)abort();
            for(auto &arr:modes)for(auto &v:arr)if(fscanf(f,"%d",&v)!=1||v<0||v>16)abort();
            fclose(f);
        }
    }
    ~GqaStats(){
        fprintf(stderr,"P12 selective_dispatch=%ld mode=%d\n",scans12,sparse);
        for(int k=0;k<2;k++)for(int b=0;b<2;b++)for(int n=0;n<4;n++)
            if(used[k][b][n])fprintf(stderr,"P11 kv=%d bucket=%d nq=%d mode=%d dispatch=%ld\n",k,b,n+1,recipe[k][b][n],used[k][b][n]);
        fprintf(stderr,"P7 attention calls=%d hits=%d profile=%d\n",calls,hits,mode);}
} static g;
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx,ggml_tensor *dst){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_flash_attn_ext)>(dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor"));
    if(!ref)abort();
    g.calls++;
    auto *q=dst->src[0],*k=dst->src[1],*v=dst->src[2],*m=dst->src[3];
    float op[3];memcpy(op,dst->op_params,sizeof(op));
    const bool quant=k->type==GGML_TYPE_Q8_0;
    int bucket=k->ne[1]==256?0:k->ne[1]<=12288?1:2;
    int mode=g.mode<0?g.modes[quant][bucket]:g.mode;
    if(!mode || mode>16 || (mode>=13 && k->ne[1]!=256) || !m || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
       q->ne[0]!=128 || (q->ne[1]!=1 && (!getenv("PASCAL_MULTI") || q->ne[1]<2 || q->ne[1]>4 || getenv("PASCAL_CHECK_ATTN"))) || m->ne[1]<q->ne[1] || q->ne[2]!=28 || q->ne[3]!=1 || q->nb[0]!=4 ||
       q->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
       ggml_nelements(dst)!=28*128*q->ne[1] || k->ne[0]!=128 || k->ne[2]!=4 || k->ne[3]!=1 ||
       k->ne[1]<256 || k->ne[1]%128 || k->ne[1]>16640 || !ggml_are_same_shape(k,v) ||
       k->type!=v->type || (!quant && k->type!=GGML_TYPE_F16) ||
       k->nb[0]!=ggml_type_size(k->type) || v->nb[0]!=k->nb[0] ||
       m->type!=GGML_TYPE_F16 || m->nb[0]!=2 || m->ne[0]<k->ne[1] ||
       m->ne[2]!=1 || m->ne[3]!=1 || op[1]!=0 || op[2]!=0){
        ref(ctx,dst);return;
    }
    Inputs a{(const float*)q->data,(const unsigned char*)k->data,(const unsigned char*)v->data,(const half*)m->data,
        int(q->nb[2]/4),int(k->nb[1]),int(k->nb[2]),int(v->nb[1]),int(v->nb[2]),int(k->ne[1]),op[0]};
    static int lastlen=0;
    g.hits++;
    if(lastlen!=a.len)fprintf(stderr,"P7 grouped mode=%d kv=%s len=%d qstep=%d ks=%d kh=%d vs=%d vh=%d scale=%g\n",mode,ggml_type_name(k->type),a.len,a.qs,a.ks,a.kh,a.vs,a.vh,a.scale);
    lastlen=a.len;
    if(getenv("PASCAL_CHECK_ATTN")) ref(ctx,dst);
    const int tile=(mode==1||mode==7||mode==10)?32:(mode==3||mode==6||mode==9||mode==12)?128:64;
    const int nq=q->ne[1],nt=a.len/tile;
    bool joint=mode==12 && nq>1 && !getenv("PASCAL_LONG_SERIAL");
    ggml_cuda_pool_alloc<Split> buf(ctx.pool(),28*nt*(joint?nq:1));
    ggml_cuda_pool_alloc<float> test(ctx.pool());
    float *output=(float*)dst->data;
    if(getenv("PASCAL_CHECK_ATTN"))output=test.alloc(28*128);
    if (q->ne[1]>1 && mode==16 && !quant && a.len==256 && !getenv("PASCAL_SERIAL")){
        direct7<false,16,16><<<dim3(28,q->ne[1]),512,0,ctx.stream()>>>(a,output,q->nb[1]/4,m->nb[1]/2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if(a.len>=8192 && mode==12 && (nq==1||joint) && !getenv("PASCAL_CHECK_ATTN")){
        int b=a.len>12288;
        int layer=layer12(k);
        if(layer<0 || layer>=28){
            static bool seen=false;
            if(!seen)fprintf(stderr,"P12 unknown k=%s view=%s q=%s out=%s\n",k->name,k->view_src?k->view_src->name:"no",q->name,dst->name);
            seen=true;
        }
        Plan12 p=plan12(nt,layer,g.sparse);
        if(layer>=0&&layer<28&&!g.active12[b][layer]++)
            fprintf(stderr,"P12 depth=%d layer=%d kv=%s tiles=%d/%d\n",a.len,layer,ggml_type_name(k->type),p.count,nt);
        if(p.count<nt) {
            g.scans12++;
            auto grid=dim3(p.count*nq,4);
            if(quant)tiled11<true,4,2,false,false,true><<<grid,128,0,ctx.stream()>>>(a,buf.get(),nq,q->nb[1]/4,m->nb[1]/2,p);
            else tiled11<false,4,2,false,false,true><<<grid,128,0,ctx.stream()>>>(a,buf.get(),nq,q->nb[1]/4,m->nb[1]/2,p);
            merge7<8><<<28*nq,dim3(32,8),0,ctx.stream()>>>(buf.get(),output,p.count);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        int choice=g.recipe[quant][b][nq-1];
        g.used[quant][b][nq-1]++;
        if(choice){
            if(quant)launch11<true>(choice,a,buf.get(),output,nq,q->nb[1]/4,m->nb[1]/2,ctx.stream());
            else launch11<false>(choice,a,buf.get(),output,nq,q->nb[1]/4,m->nb[1]/2,ctx.stream());
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (joint) {
        if(quant)group2x<true,128,16><<<dim3(nt*nq,4),128,0,ctx.stream()>>>(a,buf.get(),nq,q->nb[1]/4,m->nb[1]/2);
        else group2x<false,128,16><<<dim3(nt*nq,4),128,0,ctx.stream()>>>(a,buf.get(),nq,q->nb[1]/4,m->nb[1]/2);
        merge7<8><<<28*nq,dim3(32,8),0,ctx.stream()>>>(buf.get(),output,nt);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (int i=0;i<q->ne[1];i++) {
        Inputs part=a;
        part.q=a.q+i*(q->nb[1]/4);
        part.mask=a.mask+i*(m->nb[1]/2);
        if(quant)group_launch<true>(mode,part,buf.get(),output+3584*i,ctx.stream());
        else group_launch<false>(mode,part,buf.get(),output+3584*i,ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    if(output!=dst->data){
        float x[3584],y[3584];
        CUDA_CHECK(cudaMemcpyAsync(x,output,sizeof(x),cudaMemcpyDeviceToHost,ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(y,dst->data,sizeof(y),cudaMemcpyDeviceToHost,ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        double mx=0,ss=0,norm=0;
        for(int i=0;i<3584;i++){
            double d=double(x[i])-y[i];
            if(!std::isfinite(d))abort();
            mx=fmax(mx,fabs(d));ss+=d*d;norm+=double(y[i])*y[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(dst->data,output,sizeof(x),cudaMemcpyDeviceToDevice,ctx.stream()));
        fprintf(stderr,"P7 verify %d %.9g %.9g %.9g\n",a.len,mx,ss,norm);
    }
}
