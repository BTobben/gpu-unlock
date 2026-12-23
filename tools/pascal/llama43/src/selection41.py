"""Median CUDA times for exact 4-column kernels. Retain native within 3%."""
import csv,statistics,json,sys
from pathlib import Path
src=Path(__file__).parent
def timings(p):
    data={}
    with p.open() as f:
        for r in csv.DictReader(f):
            shape=r['width']+' '+r['rows']
            bucket=data.setdefault(shape,{}).setdefault(r['variant'],{})
            i=int(r['round'])
            assert i not in bucket and 0<float(r['us'])<1e5
            bucket[i]=float(r['us'])
    assert set(data)=={k[2:] for k in json.loads((src/'inventory39.json').read_text())['q4'] if k.startswith('2 ')}
    for vs in data.values():
        assert set(vs)=={'native'}|{m+t for m in '049' for t in '411 221 141 412 212 241 121'.split()}
        for name,d in vs.items():
            assert sorted(d)==list(range(21))
            vs[name]=statistics.median(d.values())
    return data
def choose(data):
    return {shape:(min(v,key=v.get) if min(v.values())<.97*v['native'] else 'native') for shape,v in data.items()}
def code(plan):
    lines=['#pragma once','#include "four41.cuh"','#include "dispatch38.cuh"','namespace t41 {','inline d38::Func select(int k,int rows){']
    for shape,v in sorted(plan.items()):
        if v=='native':continue
        k,r=map(int,shape.split())
        assert not r%(int(v[2])*int(v[3]))
        lines.append(f'    if(k=={k} && rows=={r})return run<{k//32},{",".join(v)}>;')
    return '\n'.join(lines+['    return nullptr;','}','}'])+'\n'
if __name__=='__main__':
    data=timings(Path(sys.argv[1]));plan=choose(data)
    for k,v in data.items():print(k,plan[k],v['native'],v[plan[k]],round(100*(v['native']/v[plan[k]]-1),2))
    (src/'dispatch41.cuh').write_text(code(plan))
    (src/'selection41.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
