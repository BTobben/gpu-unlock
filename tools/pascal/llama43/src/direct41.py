"""Generate the four-column front end from the validated phase 39 hook."""
from pathlib import Path
src=Path(__file__).parent
s=(src/'direct39.cu').read_text()
i=s.index('    if((w->type')
j=s.index('       ctx.device',i)
s=s[:i]+'''    if(w->type!=GGML_TYPE_Q4_0 || ids || f || x->ne[1]!=4 || y->ne[1]!=4 ||
'''+s[j:]
for a,b in [('direct39.cuh','four41.cuh'),('dispatch39.cuh','dispatch41.cuh'),('State39','State41'),('P39','P41'),('d39::select(s.model,w->type,k,rows)','s.model && !strcmp(s.model,"q4") ? t41::select(k,rows) : nullptr'),('tmp.alloc((pad/32)','tmp.alloc(4*(pad/32)'),('pad,1,1,1,st','pad,4,1,1,st'),('dst,0,rows,1,pad','dst,0,rows,4,pad'),('reference(ctx.pool(),rows)','reference(ctx.pool(),4*rows)'),('lhs(rows),rhs(rows)','lhs(4*rows),rhs(4*rows)'),('size_t bytes=rows','size_t bytes=4*rows'),('s.rows+=rows','s.rows+=4*rows')]:
    assert a in s,a
    s=s.replace(a,b)
Path('direct41.cu').write_text(s)
