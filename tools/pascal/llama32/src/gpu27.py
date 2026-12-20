"""One device slot per sequence. Give it exclusively to the 64-token point."""
from pathlib import Path
src=Path('server27.cpp').read_text()
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
# Never allow the phase 25 base mirror to alias the live 64-token data.
i=src.index('                                    // ON_DEVICE has')
j=src.index('                                    constexpr auto host=',i)
src=src[:i]+src[j:]
i=src.index('                                    if(!loaded25 && eligible25')
j=src.index('                                    if (!loaded25 ||',i)
src=src[:i]+'''                                    if(!loaded25)loaded25=cur.load_tgt(ctx_tgt,slot.id,host);
'''+src[j:]
replace('            int task=-1,base=0,skip=0;',r'''            int task=-1,base=0,skip=0;
            llama_context * allocated=nullptr;
            std::vector<uint8_t> header;
            bool resident=false;
            int writes=0,reads=0;
            ~Side27(){fprintf(stderr,"P27 device writes=%d reads=%d header=%zu\n",writes,reads,header.size());}''')
replace('                                            const size_t size=pt.bytes.size();',r'''                                            const bool device=n==64 && side.resident;
                                            const size_t size=device?side.header.size():pt.bytes.size();
                                            const uint8_t *buf=device?side.header.data():pt.bytes.data();''')
replace('ctx_tgt,pt.bytes.data(),size,slot.id,host','ctx_tgt,buf,size,slot.id,device?gpu:host')
replace('                                            reuse.n_past+=n;','''                                            if(device)++side.reads;
                                            reuse.n_past+=n;''')
replace('                                if(n==52691548 && pt.save(ctx_tgt,slot.id,n))',r'''                                if(delta==64){
                                    side.resident=false;
                                    size_t free,total;
                                    constexpr auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY|LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
                                    const size_t header=llama_state_seq_get_size_ext(ctx_tgt,slot.id,flags);
                                    if(n==52691548 && header>0 && header<(1u<<20) &&
                                       cudaMemGetInfo(&free,&total)==cudaSuccess &&
                                       free>(212u<<20)+(side.allocated==ctx_tgt?0:n)){
                                        side.header.resize(header);
                                        if(llama_state_seq_get_data_ext(ctx_tgt,side.header.data(),header,slot.id,flags)==header){
                                            side.resident=pt.valid=true;
                                            side.allocated=ctx_tgt;
                                            ++side.writes;
                                        }
                                    }
                                }
                                if(pt.valid || (n==52691548 && pt.save(ctx_tgt,slot.id,n)))''')
replace('delta,side.base,pt.pinned);','delta,side.base,delta==64 && side.resident?0:pt.pinned);')
Path('gpu27.cpp').write_text(src)
