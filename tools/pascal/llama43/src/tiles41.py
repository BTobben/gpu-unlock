"""Select tiles by CUDA event time for each actual prompt matrix shape."""
from pathlib import Path
import statistics,json,sys,re
s=Path(__file__).parent
def times(path):
    data={}
    for k,r,n,t,i,v in re.findall(r'P41 tile (\d+) (\d+) (\d+) (\d+) (\d+) ([0-9.]+)',path.read_text()):
        shape=f'{k} {r} {n}'
        d=data.setdefault(shape,{}).setdefault(int(t),{})
        assert int(i) not in d and 0<float(v)<10000
        d[int(i)]=float(v)
    assert data
    for vs in data.values():
        assert set(vs)=={32,56,64}
        for t,d in vs.items():
            assert sorted(d)==list(range(15))
            vs[t]=statistics.median(d.values())
    return data
def choose(data):
    return {shape:(min(v,key=v.get) if min(v.values())<.97*v[64] else 64) for shape,v in data.items()}
def code(plan):
    lines=['#pragma once','inline int tile41(int k,int r,int n){']
    for shape,v in sorted(plan.items()):
        if v==64:continue
        k,r,n=map(int,shape.split())
        lines.append(f'    if(k=={k} && r=={r} && n=={n})return {v};')
    return '\n'.join(lines+['    return 64;','}'])+'\n'
if __name__=='__main__':
    data=times(Path(sys.argv[1]));plan=choose(data)
    for k,v in sorted(data.items()):print(k,plan[k],v,round(100*(v[64]/v[plan[k]]-1),2))
    (s/'tiles41plan.h').write_text(code(plan))
    (s/'tiles41.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
