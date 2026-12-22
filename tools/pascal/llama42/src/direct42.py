"""One fixed immutable model per process, as in serve.sh. Keep phase 39 as fallback."""
from pathlib import Path
src=Path(__file__).with_name('direct39.cu').read_text()
src=src.replace('#include "dispatch39.cuh"','#include "planes42.cuh"\n#include <unordered_map>')
src=src.replace('State39','State42').replace('~State42(){','''struct Copy {uint2 *data; const ggml_backend_buffer *buffer; int k, rows; cudaStream_t stream;};
    std::unordered_map<const void*,Copy> cache;
    size_t reserved=0;
    ~State42(){''')
src=src.replace('P39 direct=%zu checked=%zu floats=%zu copies=0\\n",calls,checked.size(),rows);',
'''P42 planes=%zu checked=%zu floats=%zu copies=%zu bytes=%zu\\n",calls,checked.size(),rows,cache.size(),reserved);
        for(auto &entry:cache)cudaFree(entry.second.data);''')
a=src.index('    auto run=')
b=src.index('    // x->data',a)
src=src[:a]+'''    if(!s.model || strcmp(s.model,"q4") || w->type!=GGML_TYPE_Q4_0 ||
       !((k==2560 && rows==1024)||(k==4096 && rows==2560)))return ref(ctx,w,x,ids,y,f);
    auto run=k==2560?p42::run<80,1,2,4,3>:p42::run<128,1,4,4,3>;
    auto st=ctx.stream();
    auto it=s.cache.find(w->data);
    if(it==s.cache.end()){
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(st,&status));
        size_t bytes=size_t(rows)*k/32*sizeof(block_q4_0);
        if(status!=cudaStreamCaptureStatusNone || s.reserved+bytes>72u*1024*1024)return ref(ctx,w,x,ids,y,f);
        size_t free,total;
        CUDA_CHECK(cudaMemGetInfo(&free,&total));
        if(free<bytes+512u*1024*1024)return ref(ctx,w,x,ids,y,f);
        uint2 *p;
        auto err=cudaMalloc(&p,bytes);
        if(err==cudaErrorMemoryAllocation){cudaGetLastError();return ref(ctx,w,x,ids,y,f);}
        CUDA_CHECK(err);
        int n=rows*k/32;
        p42::pack<<<(n+255)/256,256,0,st>>>((const block_q4_0*)w->data,p,n);
        CUDA_CHECK(cudaGetLastError());
        it=s.cache.emplace(w->data,State42::Copy{p,w->buffer,k,rows,st}).first;
        s.reserved+=bytes;
    }
    const auto &copy=it->second;
    if(copy.k!=k || copy.rows!=rows || copy.stream!=st || copy.buffer!=w->buffer)return ref(ctx,w,x,ids,y,f);
'''+src[b:]
Path('direct42.cu').write_text(src.replace('run(w->data,a','run(copy.data,a').replace('P39 ','P42 '))
