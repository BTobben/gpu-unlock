"""Generate the Qwen3.5-4B-only dispatch from the pinned phase-22 source."""
from kernels29 import sub
from pathlib import Path
src=Path('q4phase22.cu').read_text()
def replace(a,b):
    global src
    src=sub(src,a,b)
replace('#include "launch22.cuh"','''#include "launch22.cuh"
#include "kernels29.cuh"
#include "launch29.cuh"
#include <vector>''')
replace('long q4=0','long four=0,checked=0,floats=0;\n    long q4=0')
replace('    ~Copies(){',r'''    ~Copies(){
        fprintf(stderr,"P29 packed=%ld four=%ld checked=%ld floats=%ld\n",bytes,four,checked,floats);''')
replace('stripe(void *dst','stripe(const void *src,void *dst')
replace('stripe14<K,false><<<rows/4,256,0,stream>>>((uint4*)dst);','stripe29<K,false><<<rows/4,256,0,stream>>>((const uint4*)src,(uint4*)dst);')
replace('stripe<K>(p,rows','stripe<K>(w->data,p,rows')
replace('''        CUDA_CHECK(cudaMemcpyAsync(p,w->data,bytes,cudaMemcpyDeviceToDevice,st));
        if(w->type==GGML_TYPE_Q6_K)plane_layout(p,rows,false,st);''','''        if(w->type==GGML_TYPE_Q6_K)pack_head29(w->data,p,rows,st);''')
replace('launch_head22<10>','launch_head29')
replace('launch_mat22<K>', 'launch_mat29<K>')
replace('#define KEYS(F) F(48) F(64) F(80) F(128) F(192) F(288) F(384)', '#define KEYS(F) F(80) F(128) F(288)')
replace('bool ok=!ids&&!f&&x->ne[1]==1&&y->ne[1]==1', '''const bool four=x->ne[1]==4 && w->type==GGML_TYPE_Q4_0;
    bool ok=!ids&&!f&&(x->ne[1]==1||four)&&y->ne[1]==x->ne[1]&&
        !strcmp(getenv("MODEL20"),"q4") && ggml_cuda_info().devices[ctx.device].cc==610 &&
        (uintptr_t)w->data%16==0''')
replace('void *packed=ok?copy20(w,st):nullptr;', '''// Do not initialize a layout during a multi-token prefill.
    void *packed=ok && (!four || cache.table.count(w->data))?copy20(w,st):nullptr;''')
replace('tmp.alloc(pitch*','tmp.alloc(x->ne[1]*pitch*')
replace('pad,1,1,1,st);','pad,x->ne[1],1,1,st);')
replace('    if(w->type==GGML_TYPE_Q6_K){',r'''    if(four){
        ++cache.four;
        switch(k/32){
#define RUN4(K) case K:launch_four29<K>((const unsigned char*)packed,a,pitch,out,rows,st);break;
            KEYS(RUN4)
#undef RUN4
            default:abort();
        }
    }else if(w->type==GGML_TYPE_Q6_K){''')
i=src.rindex('    CUDA_CHECK(cudaGetLastError());')
src=src[:i]+r'''    // Compare the same Q8_1 activation. Fused SwiGLU writes directly to
    // this buffer and deliberately leaves x->data unmaterialized.
    if(getenv("TRACE20")){
        static thread_local std::unordered_map<const void*,bool> seen;
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(st,&status));
        if(status==cudaStreamCaptureStatusNone && (four || seen.emplace(w->data,true).second)){
            const int count=rows*x->ne[1];
            ggml_cuda_pool_alloc<float> reference(ctx.pool(),count);
            ggml_cuda_op_mul_mat_vec_q(ctx,w,x,y,(const char*)w->data,nullptr,
                (const char*)a,reference.get(),0,rows,x->ne[1],pad,st);
            std::vector<float> lhs(count),rhs(count);
            size_t bytes=count*sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(lhs.data(),out,bytes,cudaMemcpyDeviceToHost,st));
            CUDA_CHECK(cudaMemcpyAsync(rhs.data(),reference.get(),bytes,cudaMemcpyDeviceToHost,st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if(memcmp(lhs.data(),rhs.data(),bytes)){
                fprintf(stderr,"P29 mismatch %s K=%d rows=%d N=%lld\n",w->name,k,rows,(long long)x->ne[1]);
                abort();
            }
            if(four)++cache.checked;
            cache.floats+=count;
        }
    }
'''+src[i:]
Path('q4phase29.cu').write_text(src)
