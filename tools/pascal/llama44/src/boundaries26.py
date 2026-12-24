"""One changed input ID at a time, including each of the last four."""
import json
def exercise(prefix,infer):
    old=0
    for d in (8192,16384):
        ids=prefix[:d]
        for n in range(old+1024,d+1,1024):infer(ids[:n],1)
        old=d
        for offset in (0,31,32,63,64,96,123,-256,64,32,124,125,126,127):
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
