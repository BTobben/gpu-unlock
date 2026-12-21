"""Generate one b13525 scheduler function. The original slot structures stay ABI-compatible."""
from pathlib import Path
src=Path('llama/tools/server/server-context.cpp').read_text()
def change(old,new):
    global src
    assert src.count(old)==1,old
    src=src.replace(old,new)
change('    void pre_decode() {','''    __attribute__((used,noinline)) void pre_decode() {
        // The pointer is consulted only during this call, after the exact
        // checkpoint has actually been restored in the single live slot.
        const common_prompt_checkpoint * restored22 = nullptr;
        const bool single22 = slots.size()==1 && !ctx_dft;
        static thread_local unsigned long hits22=0;
        static const int tail22 = 128;''')
change('                                        // restore the draft\'s speculative state','''                                        if (single22 && cur.n_tokens==reuse.n_past) restored22=&cur;
                                        // restore the draft's speculative state''')
change('                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);','''                        if (restored22 && !slot.prompt.checkpoints.empty() &&
                            slot.prompt.checkpoints.back().get()==restored22 &&
                            restored22->n_tokens==n_tokens_start && restored22->pos_min==pos_min &&
                            restored22->pos_max==pos_max) {
                            fprintf(stderr,"P22 reused checkpoint=%lld tail=%d hits=%lu\\n",
                                    (long long)n_tokens_start,tail22,++hits22);
                        } else {
                            create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                        }
                        restored22=nullptr;''')
Path('server22.cpp').write_text(src)
