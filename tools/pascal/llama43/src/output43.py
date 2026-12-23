"""Generate a single-column projection for one immutable sm_61 model."""
from pathlib import Path
src=Path(__file__).with_name('output37.cu').read_text()
a=src.index('#include "dispatch37.cuh"')
b=src.index('namespace {',a)
src=src[:a]+'#include "head43.cuh"\n'+src[b:]
src=src.replace('State37','State43').replace('P37 ','P43 ').replace('~State43(){','''ggml_backend_buffer_t buffer=nullptr;
    cudaStream_t stream=nullptr;
    ~State43(){
        if(copy)cudaFree(copy);''')
a=src.index('    auto plan=');b=src.index('    if(!s.copy)',a)
src=src[:a]+'''    const char *model=getenv("MODEL20");
    auto st=ctx.stream();
    auto &s=state;
    if(k!=2560 || rows!=248320 || pad!=k || !model || strcmp(model,"q4") ||
       (s.copy && (s.src!=w->data || s.buffer!=w->buffer || s.stream!=st)))
        return ref(ctx,w,x,ids,y,f);
'''+src[b:]
a=src.index('        store32<');b=src.index('    // x->data',a)
src=src[:a]+'''        s.buffer=w->buffer;s.stream=st;
        h43::pack(w->data,s.copy,rows,st);
    }
'''+src[b:]
a=src.index('#ifdef PACK37');b=src.index('    ++s.calls;',a)
src=src[:a]+'''    s.path="431";
    h43::run<1,4,3,true>(s.copy,a,out,rows,st);
'''+src[b:]
Path('output43.cu').write_text(src)
