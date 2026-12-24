"""Use phase 43's single-column arithmetic directly on immutable GGUF weights."""
from pathlib import Path
src=Path(__file__).with_name('output37.cu').read_text()
a=src.index('#include "dispatch37.cuh"')
b=src.index('namespace {',a)
src=src[:a]+'#include "head43.cuh"\n'+src[b:]
src=src.replace('State37','State44').replace('P37 ','P44 ').replace('    const void *src=nullptr;\n    void *copy=nullptr;\n','')
a=src.index('    auto plan=');b=src.index('    // x->data',a)
src=src[:a]+'''    const char *model=getenv("MODEL20");
    if(k!=2560 || rows!=248320 || pad!=k || !model || strcmp(model,"q4"))
        return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    auto &s=state;
'''+src[b:]
a=src.index('#ifdef PACK37');b=src.index('    ++s.calls;',a)
src=src[:a]+'''    s.path="430";
    h43::run<1,4,3,false>(w->data,a,out,rows,st);
'''+src[b:]
Path('output44.cu').write_text(src)
