"""Only the number of tokens actually reused may differ between profiles."""
def accounting(r,full):
    u=dict(r['usage'])
    assert u['total_tokens']==u['prompt_tokens']+u['completion_tokens']
    assert u['prompt_tokens']==r['depth']
    if full:
        # The wide 4B tasks share 73 or 75 tokens in their last block.
        # Both full profiles use the checkpoint after 72. Stock uses the block start.
        tail=128 if '-stock-' in r['tag'] else 56
        assert r['timings']['prompt_n']==tail
        assert u.pop('prompt_tokens_details')=={'cached_tokens':r['timings']['cache_n']}=={'cached_tokens':r['depth']-tail}
    return u
