"""Only pay for the second snapshot when repeated prefixes approach 64 tokens."""
from pathlib import Path
src=Path('server27.cpp').read_text()
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
replace('            int task=-1,base=0,skip=0;', '''            int task=-1,base=0,skip=0;
            bool build64=false;''')
replace(r'''                                        fprintf(stderr,"P27 base=%d shared=%d skip=%d\n",side.base,n_prefix-side.base,side.skip);''',r'''                                        // Observed overlap is only a cost signal. Both identity
                                        // and the entire token match remain mandatory for a load.
                                        const int shared=n_prefix-side.base;
                                        side.build64=side.task>=0 && side.skip==32 && shared>=48;
                                        if(side.skip<64)side.point[1].valid=false;
                                        fprintf(stderr,"P28 base=%d shared=%d skip=%d new64=%d\n",
                                                side.base,shared,side.skip,side.build64);''')
replace('slot.prompt.n_tokens()==side.base+64','(side.build64 && slot.prompt.n_tokens()==side.base+64)')
# A base mirror competes for VRAM with the live desktop. It is not read on
# 32 or 64 hits. Keep the two pinned host snapshots, with no VRAM mirror.
i=src.index('                                    // ON_DEVICE has')
j=src.index('                                    constexpr auto host=',i)
src=src[:i]+src[j:]
replace('                                    constexpr auto gpu=host | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;','')
i=src.index('                                    if(!loaded25 && eligible25')
j=src.index('                                    if (!loaded25 ||',i)
src=src[:i]+'''                                    if(!loaded25)loaded25=cur.load_tgt(ctx_tgt,slot.id,host);
'''+src[j:]
Path('server28.cpp').write_text(src)
