"""Visit all eight points, both sides of each cut, then invalidate and refill."""
import json
offsets=(88,87,80,79,72,71,64,63,56,55,48,47,32,31,16,15,0,16,32,48,56,64,72,80,88)
transfer_offsets=(88,63,0,72)
def exercise(prefix,infer,changes=offsets):
    old=0
    for d in (8192,16384):
        ids=prefix[:d]
        for n in range(old+1024,d+1,1024):infer(ids[:n],1)
        old=d
        for offset in changes:
            i=d-128+offset
            before=ids[i]
            ids[i]=1000 if before!=1000 else 2000
            r,_=infer(ids,4)
            t=r['timings']
            print(json.dumps(dict(depth=d,offset=offset,index=i,old=before,new=ids[i],
                cache=t['cache_n'],fresh=t['prompt_n'],tokens=r['tokens'],text=r['content'])),flush=True)
        # Extend the actual, mutated context instead of reverting the
        # first 8192 IDs and evicting every available checkpoint.
        prefix[:d]=ids
