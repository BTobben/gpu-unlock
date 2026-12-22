#pragma once
#include "llama-memory.h"
#include "llama-io.h"

// b13525 hybrid memory, single sequence. Use its own serialization visitor
// to validate positions and strides before touching the 8 K/V pairs.
struct Branch40 {
    using Ref=std::shared_ptr<const common_prompt_checkpoint>;
    static constexpr int rows=124, width=2048, parts=16;
    static constexpr size_t stripe=rows*width, bytes=parts*stripe;
    struct Layout final: llama_io_write_i {
        size_t total=0;
        int tensors=0;
        bool ok=true;
        std::vector<uint32_t> meta;
        uint8_t *ptr[parts]={};
        size_t n_bytes() override {return total;}
        void write(const void *src,size_t n) override {
            total+=n;
            if(tensors>=parts || !ok)return;
            if(n%4 || meta.size()*4+n>512*1024){ok=false;return;}
            auto prev=meta.size();
            meta.resize(prev+n/4);
            memcpy(meta.data()+prev,src,n);
        }
        void write_tensor(ggml_tensor *t,size_t off,size_t n) override {
            total+=n;
            int k=tensors++;
            if(!ok)return;
            if(k>=parts){
                cudaPointerAttributes a{};
                ok=t->type==GGML_TYPE_F32 && t->data &&
                    cudaPointerGetAttributes(&a,t->data)==cudaSuccess &&
                    a.type==cudaMemoryTypeDevice && a.device==0;
                return;
            }
            cudaPointerAttributes a{};
            if(meta.size()<2 || off || n!=size_t(meta[1])*width ||
               !t->data || t->type!=GGML_TYPE_F16 || t->ne[0]!=1024 ||
               t->nb[1]!=width || t->ne[1]<meta[1] ||
               cudaPointerGetAttributes(&a,t->data)!=cudaSuccess ||
               a.type!=cudaMemoryTypeDevice || a.device!=0){ok=false;return;}
            ptr[k]=static_cast<uint8_t*>(t->data);
        }
        bool inspect(llama_context *ctx,int base){
            llama_get_memory(ctx)->state_write(*this,0,0);
            if(!ok || tensors!=64 || meta.size()<2 || meta[0]!=1 ||
               meta[1]<unsigned(base+rows) || meta[1]>17408 ||
               meta.size()!=2+6*meta[1]+4+3*parts || meta[2+6*meta[1]] ||
               meta[3+6*meta[1]]!=8){
                fprintf(stderr,"P40 bypass ok=%d tensors=%d meta=%zu cells=%u\n",
                        ok,tensors,meta.size(),meta.size()>1?meta[1]:0);
                return false;
            }
            for(unsigned i=0;i<meta[1];++i)
                if(meta[2+6*i]!=i || meta[3+6*i]!=1 || meta[7+6*i]!=0)return false;
            for(auto &p:ptr)p+=base*width;
            return true;
        }
    };
    struct Entry {
        Ref end;
        std::vector<uint32_t> meta;
        std::weak_ptr<const common_prompt_checkpoint> owner;
        llama_context *ctx=nullptr;
        std::vector<llama_token> ids;
        uint8_t *buf=nullptr;
        uint64_t stamp=0;
        ~Entry(){if(buf)cudaFreeHost(buf);}
    } e[2];
    cudaStream_t stream=nullptr;
    uint64_t tick=0;
    int task=-1;
    Ref hit;
    ~Branch40(){if(stream)cudaStreamDestroy(stream);}
    void copy(const Layout &l,uint8_t *host,bool save){
        for(int i=0;i<parts;++i){
            auto *d=l.ptr[i], *h=host+i*stripe;
            if(cudaMemcpyAsync(save?h:d,save?d:h,stripe,save?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,stream)!=cudaSuccess)
                GGML_ABORT("branch transfer failed");
        }
        if(cudaStreamSynchronize(stream)!=cudaSuccess)GGML_ABORT("branch synchronization failed");
    }
    void save(llama_context *ctx,Ref owner,Ref end,const server_tokens &ids){
        if(!owner || !end || end->n_tokens!=owner->n_tokens+rows ||
           end->pos_max+1!=end->n_tokens || end->pos_min!=end->pos_max ||
           end->data_tgt.size()!=52691548 || end->id_task<0)return;
        const uint32_t header[]={0xaf143cd8u,0,1,uint32_t(end->pos_max),0,0,32};
        if(memcmp(end->data_tgt.data(),header,sizeof(header)))return;
        Layout l;
        // The native partial checkpoint just completed on this thread.
        if(!l.inspect(ctx,owner->n_tokens) || l.meta[1]!=end->n_tokens)return;
        for(int i=0;i<end->n_tokens;++i)if(l.meta[6+6*i]!=uint32_t(ids[i])){fprintf(stderr,"P40 rejected token at %d\n",i);return;}
        Entry &x=e[e[1].stamp<e[0].stamp];
        if(!stream && cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess)GGML_ABORT("branch stream");
        if(!x.buf && cudaMallocHost(reinterpret_cast<void **>(&x.buf),bytes)!=cudaSuccess){
            cudaGetLastError();return;
        }
        x.end.reset();
        x.ids.resize(end->n_tokens);
        for(int j=0;j<end->n_tokens;++j)x.ids[j]=ids[j];
        copy(l,x.buf,true);
        x.meta=std::move(l.meta);
        x.end=end;x.owner=owner;x.ctx=ctx;x.stamp=++tick;
        fprintf(stderr,"P40 save base=%lld bytes=%zu\n",(long long)owner->n_tokens,bytes);
    }
    // Native full restore rebuilds M-RoPE coordinates, token ids and the
    // recurrent head. Only the unchanged, dense KV prefix stays in place.
    struct Reader final: llama_io_read_i {
        const Entry &x;
        cudaStream_t stream;
        size_t at=0,rt=8,logical=0;  // Skip checked context magic and sequence id.
        int tensors=0;
        Reader(const Entry &x,cudaStream_t stream):x(x),stream(stream){}
        size_t n_bytes() override {return logical;}
        void read(void *dst,size_t n) override {
            if(tensors<parts){
                if(at+n>x.meta.size()*4)GGML_ABORT("KV metadata truncated");
                memcpy(dst,reinterpret_cast<const uint8_t*>(x.meta.data())+at,n);
                at+=n;
            }else{
                if(rt+n>x.end->data_tgt.size())GGML_ABORT("state metadata truncated");
                memcpy(dst,x.end->data_tgt.data()+rt,n);
                rt+=n;
            }
            logical+=n;
        }
        void read_tensor(ggml_tensor *t,size_t off,size_t n) override {
            logical+=n;
            const uint8_t *src;
            uint8_t *dst=static_cast<uint8_t*>(t->data)+off;
            if(tensors<parts){
                if(off || n!=x.ids.size()*width || t->type!=GGML_TYPE_F16)
                    GGML_ABORT("non-dense branch destination");
                dst+=n-stripe;n=stripe;src=x.buf+tensors*stripe;
            }else{
                if(rt+n>x.end->data_tgt.size() || t->type!=GGML_TYPE_F32 ||
                   off+n>ggml_nbytes(t))GGML_ABORT("recurrent destination mismatch");
                src=x.end->data_tgt.data()+rt;rt+=n;
            }
            if(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream)!=cudaSuccess)
                GGML_ABORT("branch upload failed");
            ++tensors;
        }
        void finish(){
            if(at!=x.meta.size()*4 || rt!=x.end->data_tgt.size() || tensors!=64 ||
               cudaStreamSynchronize(stream)!=cudaSuccess)GGML_ABORT("incomplete branch restore");
        }
    };
    bool restore(llama_context *ctx,Ref owner,const server_tokens &ids,int id){
        hit.reset();task=-1;
        for(auto &x:e){
            if(!x.end || x.ctx!=ctx || x.owner.lock()!=owner)continue;
            int n=owner->n_tokens+rows;
            if(int(x.ids.size())!=n)continue;
            int j=0;
            while(j<n && x.ids[j]==ids[j])++j;
            if(j!=n)continue;
            Layout l;
            if(!l.inspect(ctx,owner->n_tokens))return false;
            if(memcmp(l.meta.data()+2,x.meta.data()+2,owner->n_tokens*24))return false;
            const auto &data=x.end->data_tgt;
            constexpr auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
            // No outstanding decode may write into this slot during restore.
            llama_synchronize(ctx);
            Reader reader(x,stream);
            try { llama_get_memory(ctx)->state_read(reader,0,0); }
            catch(...) { GGML_ABORT("branch restore failed"); }
            reader.finish();
            if(getenv("TRACE20")){
                std::vector<uint8_t> back(data.size());
                if(llama_state_seq_get_data_ext(ctx,back.data(),back.size(),0,flags)!=data.size() ||
                   memcmp(back.data(),data.data(),data.size()))GGML_ABORT("branch state mismatch");
                Layout check;
                if(!check.inspect(ctx,owner->n_tokens) || check.meta!=x.meta)
                    GGML_ABORT("branch metadata mismatch");
                copy(check,back.data(),true);
                if(memcmp(back.data(),x.buf,bytes))GGML_ABORT("branch KV mismatch");
            }
            task=id;hit=x.end;x.stamp=++tick;
            fprintf(stderr,"P40 restore prefix=%d checked=%d\n",n,getenv("TRACE20")!=nullptr);
            return true;
        }
        return false;
    }
};
