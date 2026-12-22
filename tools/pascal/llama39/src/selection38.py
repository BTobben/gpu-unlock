"""Pick the fastest direct implementation for each pinned shape, including upstream."""
from pathlib import Path
import csv,statistics as st,sys,json
from collections import defaultdict
s=Path(__file__).parent
shapes={k:[i[2:] for i in v if i.startswith('2 ')] for k,v in json.loads((s/'inventory38.json').read_text()).items()}
def options(path):
    data=defaultdict(lambda:defaultdict(dict))
    with path.open() as f:
        for v in csv.DictReader(f):
            shape=v['width']+' '+v['rows']
            t=data[shape][v['variant']]
            i=int(v['round'])
            assert i not in t and 0<float(v['us'])<1e6
            t[i]=float(v['us'])
    assert set(data)==set(sum(shapes.values(),[]))
    result={}
    for shape,variants in data.items():
        assert set(variants)=={'native'}|{str(m)+q for m in range(4) for q in ('4122','2142','4212','2222','1143','2121')}
        assert all(sorted(z)==list(range(13)) for z in variants.values())
        result[shape]={k:st.median(z.values()) for k,z in variants.items()}
    return result
def choose(data):return {shape:min(v,key=v.get) for shape,v in data.items()}
def code(plan):
    lines=['#pragma once','namespace d38 {','using Func=void(*)(const void*,const block_q8_1*,float*,int,cudaStream_t);',
           'inline Func select(const char *model,int k,int r){','    if(!model)return nullptr;']
    for name in shapes:
        for shape in shapes[name]:
            w,r=map(int,shape.split())
            pick=plan[shape]
            if pick=='native':continue
            assert not r%(int(pick[1])*int(pick[3]))
            lines.append(f'    if(k=={w} && r=={r} && !strcmp(model,"{name}"))return run<{w//32},{",".join(pick)}>;')
    return '\n'.join(lines+['    return nullptr;','}','}'])+'\n'
if __name__=='__main__':
    data=options(Path(sys.argv[1]));plan=choose(data)
    for k,v in data.items():print(k,plan[k],round(100*(v['native']/v[plan[k]]-1),2))
    (s/'selection38.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
    (s/'dispatch38.cuh').write_text(code(plan))
