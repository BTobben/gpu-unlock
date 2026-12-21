"""Pick by median of three masked inputs. Reject any non-identical output."""
from pathlib import Path
import csv,statistics as st,sys,json
from collections import defaultdict
s=Path(__file__).parent
def options(path):
    data=defaultdict(lambda:defaultdict(dict))
    with path.open() as f:
        for v in csv.DictReader(f):
            d,n,g,i=map(int,(v['width'],v['depth'],v['gap'],v['variant']))
            group=data[f'{d} {n}'][i]
            assert g not in group and int(v['floats'])==d*(28 if d==128 else 16)
            assert 0<float(v['min_us'])<=float(v['median_us'])<=float(v['max_us'])
            ok=int(v['identical'])==1 and int(v['unequal'])==0 and float(v['max_abs'])==0
            group[g]=float(v['median_us']) if ok else None
    assert set(data)=={f'{d} {n}' for d in (128,256) for n in (8448,16640)}
    out={}
    for shape,choices in data.items():
        assert sorted(choices)==list(range(10))
        assert all(set(v)=={240,255,170} for v in choices.values())
        out[shape]={str(i):st.median(v.values()) for i,v in choices.items() if None not in v.values()}
        assert '0' in out[shape]
    return out
def choose(data):
    # ID 1 is the unmodified tile and ID 0 calls llama.cpp directly.
    return {shape:min((k for k in v if int(k)>=2),key=v.get) for shape,v in data.items()}
def code(plan):
    lines=['// Generated from bitwise-eligible candidates only.','static void apply38(ggml_backend_cuda_context &ctx,ggml_tensor *dst,int d,int n){']
    for shape in sorted(plan):
        d,n=shape.split()
        i=int(plan[shape])
        assert 2<=i<=9
        lines.append(f'    if(d=={d} && n=={n})return decode38<{d},{i-2},{1 if i==2 else 2}>(ctx,dst);')
    return '\n'.join(lines+['    abort();','}'])+'\n'
if __name__=='__main__':
    data=options(Path(sys.argv[1]));plan=choose(data)
    for k,v in data.items():print(k,plan[k],v)
    (s/'attplan38.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
    (s/'attplan38.cuh').write_text(code(plan))
