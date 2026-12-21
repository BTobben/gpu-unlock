import os,csv,statistics as st
from collections import defaultdict
from pathlib import Path
def timings(p):
    runs=defaultdict(lambda:defaultdict(dict))
    for z in csv.DictReader(p.open()):
        k=(z['type'],int(z['width']),int(z['rows']),int(z['tokens']))
        v=runs[k][z['variant']];i=int(z['round'])
        assert i not in v and float(z['us'])>0
        v[i]=float(z['us'])
    assert len(runs)==24
    for k,z in runs.items():
        assert len(z)==((10 if p.parent.name=='pilot' else 20) if k[-1]==1 else 5)
        for v in z.values():assert sorted(v)==list(range(13))
    return {k:{name:st.median(v.values()) for name,v in q.items()} for k,q in runs.items()}
if __name__=='__main__':
    d=timings(Path(os.environ['O'])/'micro/micro.csv')
    for k,z in d.items():
        print(*k,round(z['native'],2),*['%s:%+.1f'%(v,100*(z['native']/z[v]-1)) for v in sorted(z,key=z.get)[:4]])
