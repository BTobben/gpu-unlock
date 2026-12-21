"""The unmodified phase-29 checkpoint path with an extra binary audit sink."""
from pathlib import Path
src=Path('server29.cpp').read_text()
a='if(n==52691548 && pt.save(ctx_tgt,slot.id,n))'
assert src.count(a)==1
src=src.replace(a,a+'{\n                                    trace30(pt.bytes.data(),n);')
i=src.index('pt.pinned);',src.index(a))+len('pt.pinned);')
Path('shadow30.cpp').write_text('#include "state30.h"\n'+src[:i]+'\n                                }'+src[i:])
