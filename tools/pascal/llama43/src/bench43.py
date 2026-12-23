"""Recompute the isolated output and sequence verification experiments."""
import csv,statistics as st,math,re
from collections import defaultdict
def table(path):
    with path.open() as f:return list(csv.DictReader(f))
def safe(path):
    t=table(path/'driver/sensors.csv')
    c,=table(path/'driver/conditions.csv')
    assert t and all(x['run']==c['run'] and 0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in t)
    assert c['mode_before']==c['mode_after']==c['mode_used']
def kernels(path):
    times=defaultdict(list)
    mismatches={}
    variants={'serial','p41','batch'}|{f'{g}{u}{p}' for g in (2,4,8) for u in (1,3) for p in (0,1)}
    for folder in ('micro','micro2'):
        safe(path/folder)
        seen=set()
        for r in table(path/folder/'micro.csv'):
            c,v,i=int(r['cols']),r['variant'],int(r['round'])
            assert (c,v,i) not in seen and c in (1,2,4) and v in variants and 0<=i<11
            assert int(r['rows'])==248320 and 0<float(r['us'])<1e6
            seen.add((c,v,i))
            neq,top=int(r['different']),int(r['topdiff'])
            assert 0<=neq<=3*c*248320 and 0<=top<=3*c
            if v!='batch' or c==1:assert neq==top==0
            else:
                assert neq>0 and mismatches.setdefault(c,(neq,top))==(neq,top)
            times[c,v].append(float(r['us']))
        assert len(seen)==3*len(variants)*11
    return {c:dict(times={v:st.median(times[c,v]) for v in sorted(variants)},
            diff=mismatches.get(c,(0,0))) for c in (1,2,4)}
def replay(path,name):
    safe(path/name)
    log=(path/name/'checks/runtime.txt').read_text()
    assert 'offloaded 33/33 layers to GPU' in log and 'GTX 1070' in log and re.search(r'flash_attn\s*=\s*enabled',log)
    if name=='split':
        a=re.findall(r'P43 split depth=(\d+) pairs=(\d+) quads=(\d+)',log)
        assert [x[0] for x in a]==['8192','16384'] and all(int(x[1])>0 and int(x[2])>0 for x in a)
    samples=defaultdict(list)
    stats={}
    seen=set()
    for r in table(path/name/'joint.csv'):
        d,i,mode,c=int(r['depth']),int(r['round']),r['mode'],int(r['cols'])
        key=d,mode,c
        assert d in (8192,16384) and i in range(3) and (key,i) not in seen
        assert (mode=='serial' and c==1) or (mode in ('native','joint','mixed') and c in (2,4))
        seen.add((key,i))
        counts=tuple(int(r[k]) for k in ('q4_calls','q6_calls','other_calls'))
        wanted=(172,1,76 if mode=='mixed' else 0) if mode in ('joint','mixed') else (0,0,0)
        assert counts==tuple(x*48//c for x in wanted)
        diff,top,err=int(r['different']),int(r['topdiff']),float(r['max_abs'])
        assert 0<=diff<=48*248320 and 0<=top<=48 and 0<=err<1e6
        if mode=='serial':assert diff==top==err==0
        if diff==0:assert err==top==0
        assert stats.setdefault(key,(diff,top,err))==(diff,top,err)
        ms=float(r['ms'])
        assert int(r['tokens'])==48 and 0<ms<1e5
        samples[key].append(ms)
    assert len(seen)==42
    return {key:(st.median(ms),*stats[key]) for key,ms in samples.items()}
