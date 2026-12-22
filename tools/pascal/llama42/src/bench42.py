"""Recompute the isolated kernel measurements. No multi-column rate enters the decode score."""
from pathlib import Path
from collections import defaultdict
import csv,statistics as st,math,json
def table(path):
    with path.open() as f:return list(csv.DictReader(f))
def kernels(path):
    inventory=json.loads((path/'src/inventory39.json').read_text())['q4']
    shapes={tuple(map(int,k.split()[1:])):v for k,v in inventory.items() if k.startswith('2 ')}
    assert len(shapes)==6
    variants='native p41 141 143 182 221 241 243 282 421 441 422 443 821'.split()
    times=defaultdict(list)
    for folder in ('micro','micro2'):
        seen=set()
        for r in table(path/folder/'micro.csv'):
            shape=int(r['width']),int(r['rows'])
            c,v,i=int(r['cols']),r['variant'],int(r['round'])
            key=shape,c,v,i
            assert key not in seen and shape in shapes and c in (1,2) and v in variants and 0<=i<21
            seen.add(key)
            us=float(r['us'])
            assert 0<us<1e6
            times[shape,c,v].append(us)
        assert len(seen)==6*2*len(variants)*21
    mat=[]
    for shape,count in shapes.items():
        one={(2560,1024):'243',(4096,2560):'443'}.get(shape,'p41')
        def med(c,v):return st.median(times[shape,c,v])
        mat.append(dict(shape=list(shape),count=count,code=one,old=med(1,'p41'),new=med(1,one),
            twice=med(2,'p41'),paired=med(2,'422'),serial_packed=2*med(1,'422')))
    att=defaultdict(list)
    for folder in ('att42','att2'):
        seen=set()
        for r in table(path/folder/'micro.csv'):
            d,g,v=int(r['depth']),int(r['gap']),int(r['variant'])
            assert d in (8448,16640) and g in (240,255,170,193,211) and v in range(16)
            assert (d,g,v) not in seen and (r['width'],r['splits'],r['floats'])==('256','15','4096')
            seen.add((d,g,v))
            assert 0<float(r['min_us'])<=float(r['median_us'])<=float(r['max_us'])<1e6
            if v in range(3,9):
                assert int(r['unequal'])>0 and r['identical']=='0' and float(r['max_abs'])>0
                continue
            assert int(r['unequal'])==0 and r['identical']=='1' and float(r['max_abs'])==0
            att[d,v].append(float(r['median_us']))
        assert len(seen)==160
    attn={str(d-256):[st.median(att[d,v]) for v in (0,b,p)] for d,b,p in ((8448,1,13),(16640,2,12))}
    speeds=defaultdict(dict)
    for r in table(path/'band/micro.csv'):
        k,i=r['kind'],int(r['round'])
        assert k in ('read','copy') and i not in speeds[k] and 0<=i<31 and int(r['bytes'])==2**28*(1+(k=='copy'))
        assert 0<float(r['ms'])<100 and abs(int(r['bytes'])/1e6/float(r['ms'])-float(r['GBs']))<.002
        speeds[k][i]=float(r['GBs'])
    assert len(speeds['read'])==len(speeds['copy'])==31
    for folder in ('micro','micro2','att42','att2','band'):
        a=table(path/folder/'driver/sensors.csv')
        assert a and all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in a)
    return dict(matrices=mat,attention=attn,band={k:st.median(v.values()) for k,v in speeds.items()})
