"""Freeze per-type choices from the event timings, without tuning on API answers."""
from pathlib import Path
import csv,statistics as st,sys,json
from collections import defaultdict
s=Path(__file__).parent
inventory=json.loads((s/'inventory39.json').read_text())
shapes=[i for i in inventory['q4'] if i.split()[0] in ('2','3','13')]
def options(path,aux=False):
    data=defaultdict(lambda:defaultdict(dict))
    expected={i for i in shapes if (not i.startswith('2 '))==aux}
    with path.open() as f:
        for v in csv.DictReader(f):
            shape,=[i for i in expected if i.split()[1:]==[v['width'],v['rows']]]
            t=data[shape][v['variant']]
            i=int(v['round'])
            assert i not in t and 0<float(v['us'])<1e6
            t[i]=float(v['us'])
    assert set(data)==expected
    result={}
    if aux:
        keys=set('native 1241 1223 2141 1421 2222 2213 2412 1413 1221 2422'.split())
    else:
        keys={'native','p38'}|{str(m)+q for m in range(4,10) for q in '4122 2143 4212 2222 1143 2121 2243 1243'.split()}
        keys|={str(m)+q for m in range(3) for q in ('2143','2243')}
    for shape,variants in data.items():
        assert set(variants)==keys
        assert all(sorted(z)==list(range(21)) for z in variants.values())
        result[shape]={k:st.median(z.values()) for k,z in variants.items()}
    return result
def choose(data):
    plan={}
    for shape,v in data.items():
        ref='p38' if 'p38' in v else 'native'
        best=min(v,key=v.get)
        plan[shape]=best if v[best]<.99*v[ref] else ref
    return plan
def code(plan):
    lines=['#pragma once','#include "dispatch38.cuh"','#include "aux39.cuh"','namespace d39 {',
        'inline d38::Func select(const char *model,ggml_type type,int k,int r){',
        '    if(!model || strcmp(model,"q4"))return nullptr;']
    for shape in shapes:
        typ,w,r=map(int,shape.split())
        pick=plan[shape]
        if pick=='native':continue
        if typ==2:
            fn='d38::select(model,k,r)' if pick=='p38' else f'run<{w//32},{",".join(pick)}>'
            if pick!='p38':assert not r%(int(pick[1])*int(pick[3]))
        else:
            assert not r%(int(pick[1])*int(pick[2]))
            fn='aux39::'+('five' if typ==13 else 'four')+'<'+','.join(pick)+'>'
        name={2:'Q4_0',3:'Q4_1',13:'Q5_K'}[typ]
        lines.append(f'    if(type==GGML_TYPE_{name} && k=={w} && r=={r})return {fn};')
    return '\n'.join(lines+['    return nullptr;','}','}'])+'\n'
if __name__=='__main__':
    data=options(Path(sys.argv[1]))|options(Path(sys.argv[2]),True)
    plan=choose(data)
    for k,v in data.items():print(k,plan[k],round(100*(v.get('p38',v['native'])/v[plan[k]]-1),2))
    (s/'selection39.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
    (s/'dispatch39.cuh').write_text(code(plan))
