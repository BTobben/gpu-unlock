"""Different endings following a cached prefix, then eviction and extension."""
import json,hashlib
# a, b, revisit a with different ending, c evicts b, b evicts a,
# revisit c with a different token in the last four, change at +123.
cases=((0,0,0),(1,0,0),(0,0,1),(2,0,1),(1,0,0),(2,0,2),(2,1,2),(2,0,3))
def exercise(prefix,infer):
    old=0
    for d in (8192,16384):
        base=d-128
        for n in range(old+1024,d+1,1024):infer(prefix[:n],1)
        old=d
        for j,(a,b,c) in enumerate(cases):
            ids=prefix[:d]
            ids[base+81]=1010+a
            ids[base+123]=1020+b
            ids[base+126]=1030+c
            r,_=infer(ids,4)
            t=r['timings']
            print(json.dumps(dict(depth=d,case=j,prefix=hashlib.sha256(json.dumps(ids[:-4]).encode()).hexdigest(),
                cache=t['cache_n'],fresh=t['prompt_n'],tokens=r['tokens'],text=r['content'])),flush=True)
        prefix[:d]=ids
