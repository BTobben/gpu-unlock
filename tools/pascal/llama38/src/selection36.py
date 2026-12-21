"""Reproduce the measured dispatch choices. Never retune a live server."""
import csv,json,sys,statistics as st,math
from pathlib import Path
from collections import defaultdict
variants={'4':(1,2,4,1),'2':(1,2,2,3),'42':(2,1,4,1),'24':(1,4,2,1)}
modes={'raw':0,'m':16,'d':20,'full':-1}
def options(p):
    runs=defaultdict(lambda:defaultdict(dict))
    for z in csv.DictReader(p.open()):
        k=(z['type'],int(z['width']),int(z['rows']))
        v=runs[k][z['variant']];i=int(z['round'])
        assert z['tokens']=='1' and i not in v and 0<float(z['us'])<1e6
        v[i]=float(z['us'])
    assert len(runs)==32
    for k,z in runs.items():
        assert set(z)=={'native'}|{m+v for m in modes for v in variants}
        for v in z.values():assert sorted(v)==list(range(13))
    return {' '.join(map(str,k)):{name:st.median(v.values()) for name,v in q.items()} for k,q in runs.items()}
def choose(speed):
    result={}
    for key,v in speed.items():
        best=lambda prefix:min((name for name in v if name.startswith(prefix)),key=v.get)
        # Prefer smaller representations when the medians are within 2%.
        fast=min(v[best(m)] for m in ('raw','m','d'))
        slim=next(best(m) for m in ('raw','m','d') if v[best(m)]<=fast*1.02)
        if v[slim]>=v["native"]:slim="native"
        result[key]=dict(port=best('full'),p36=slim)
    return result
def code(table):
    out=['#pragma once','namespace k36 {','inline Plan plan(bool five,int k,int r){']
    for profile in ('port','p36'):
        out.append('#ifdef PORT36' if profile=='port' else '#else')
        for key,z in sorted(table.items()):
            t,k,r=key.split()
            name=z[profile]
            if name=="native":continue
            mode=next(m for m in modes if name.startswith(m))
            w,g,rows,u=variants[name[len(mode):]]
            nf=int(t=='Q5_K')
            choice=f'{nf},{int(k)//256},{w},{g},{rows},{u},{modes[mode]}'
            out.append(f'    if(five=={nf} && k=={k} && r=={r})return Plan{{{modes[mode]},invoke<{choice}>}}; // {name}')
    out+=['#endif','    return Plan{0,nullptr};','}','}']
    return '\n'.join(out)+'\n'
if __name__=='__main__':
    data=options(Path(sys.argv[1]));table=choose(data)
    for k,v in data.items():
        a,b=table[k].values()
        print(k,a,b,round(v['native']/v[a],3),round(v['native']/v[b],3),round(v[a]/v[b],3))
    if len(sys.argv)>2:
        dst=Path(sys.argv[2])
        (dst/'selection36.json').write_text(json.dumps(table,indent=2)+'\n')
        (dst/'dispatch36.cuh').write_text(code(table))
