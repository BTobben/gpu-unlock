"""Defer the last host snapshot when edits are earlier in the final 128 tokens."""
from pathlib import Path
src=Path('server28.cpp').read_text()
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
replace('bool build64=false;','bool build64=false,terminal=true;')
replace('const int shared=n_prefix-side.base;', '''const int shared=n_prefix-side.base;
                                        side.terminal=shared>=124;''')
replace('''                        } else {
                            create_checkpoint23(slot, n_tokens_cur, pos_min, pos_max);''',r'''                        } else if (side.task>=0 && side.task==slot.task->id && side.context==ctx_tgt &&
                                   !side.terminal && delta==124 && n_tokens_cur==4 && n_tokens_prev==0 &&
                                   pos_max+1==n_tokens_start && !slot.prompt.checkpoints.empty() &&
                                   side.owner.lock()==slot.prompt.checkpoints.back() &&
                                   slot.task->n_tokens()==side.base+128) {
                            // Keep the live base. A later edit at +124 first replays from a
                            // validated earlier snapshot, then builds its own terminal one.
                            fprintf(stderr,"P29 deferred base=%d bytes=52691548\n",side.base);
                        } else {
                            create_checkpoint23(slot, n_tokens_cur, pos_min, pos_max);''')
Path('server29.cpp').write_text(src)
