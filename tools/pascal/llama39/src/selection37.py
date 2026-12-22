"""Offline selection only. Runtime dispatch is frozen and GGUF-specific."""
from pathlib import Path
import csv,statistics as st,sys,json
from collections import defaultdict
from profile37 import KEYS
SHAPES=dict(zip(KEYS,[(2048,65536),(2048,128000),(1024,248320),(2048,248320),
    (2560,248320),(2560,248320),(2560,248320),(3584,152064),(4096,248320)],strict=True))
def options(path):
    data=defaultdict(lambda:defaultdict(dict))
    with path.open() as f:
        for v in csv.DictReader(f):
            s=int(v['width']),int(v['rows'])
            t=data[s][v['variant']]
            i=int(v['round'])
            assert i not in t and 0<float(v['us'])<1e6
            t[i]=float(v['us'])
    assert set(data)==set(SHAPES.values())
    result={}
    for shape,variants in data.items():
        assert set(variants)=={'native','packed'}|{str(m)+q for m in range(3) for q in ('213','414','222','424','811')}
        assert all(sorted(z)==list(range(11)) for z in variants.values())
        result[' '.join(map(str,shape))]={k:st.median(z.values()) for k,z in variants.items()}
    return result
def choose(data):
    return {shape:min((k for k in v if k!='packed'),key=v.get) for shape,v in data.items()}
def code(plan):
    lines=['#pragma once','namespace h37 {','using Func=void(*)(const void*,const block_q8_1*,float*,int,cudaStream_t);',
           'struct Choice {const char *name;Func run;};','inline Choice select(const char *model,int k,int r){',
           '    if(!model)return {};']
    for name in KEYS:
        w,r=SHAPES[name]
        pick=plan[f'{w} {r}']
        fn='nullptr' if pick=='native' else f'run<{w//256},{",".join(pick)}>'
        lines.append(f'    if(k=={w} && r=={r} && !strcmp(model,"{name}"))return {{"{pick}",{fn}}};')
    return '\n'.join(lines+['    return {};','}','}'])+'\n'
if __name__=='__main__':
    data=options(Path(sys.argv[1]));plan=choose(data)
    for k,v in data.items():
        print(k,plan[k],*(round(v[x],2) for x in ('native','packed',plan[k])))
    if len(sys.argv)>2:
        out=Path(sys.argv[2])
        (out/'selection37.json').write_text(json.dumps(plan,indent=2)+'\n')
        (out/'dispatch37.cuh').write_text(code(plan))
