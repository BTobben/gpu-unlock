"""Refuse to benchmark the selected modes if any attention value differs."""
import os
from pathlib import Path
lines=(Path(os.environ['O'])/'checks/attention.txt').read_text().splitlines()[1:]
scores={}
for l in lines:
    length,n,m,bad,err,us=l.split()
    key=int(length),int(n),int(m)
    assert key not in scores and float(us)>0
    scores[key]=int(bad),float(err),float(us)
for length in [8192,8448,12544,16384,16640]:
    for n in [1,2,3]:
        mode=4 if n==1 else 5
        a,b,us=scores[length,n,mode]
        assert a==0 and b==0 and scores[length,n,-1][:2]==(0,0.),(length,n,mode,a,b)
        print(length,n,mode,round(scores[length,n,-1][2]/us,3))
