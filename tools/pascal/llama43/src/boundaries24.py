"""Probe prefix lengths around tile boundaries with exact token inputs, outside timing runs."""
import json
def exercise(prefix,infer):
    d=8192
    ids=prefix[:d]
    for n in range(1024,d+1,1024):infer(ids[:n],1)
    # Mutations accumulate. Only change one input ID per request. A negative
    # position invalidates the old checkpoint, even if the last 128 match.
    for offset in (0,31,32,63,64,96,123,-256,64,32):
        i=d-128+offset
        before=ids[i]
        ids[i]=1000 if before!=1000 else 2000
        r,_=infer(ids,4)
        t=r['timings']
        print(json.dumps(dict(offset=offset,depth=d,index=i,old=before,new=ids[i],
            cache=t['cache_n'],fresh=t['prompt_n'],tokens=r['tokens'],text=r['content'])),flush=True)
