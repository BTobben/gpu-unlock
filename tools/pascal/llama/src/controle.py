"""Audit the measured allocation, selected ranges, numerics and prefix cost."""
from pathlib import Path
import os,json,re,csv,math
o=Path(os.environ['O'])
z=json.loads((o/'summary.json').read_text())
log=(o/'checks/runtime.txt').read_text().splitlines()
checks={}
for tag in sorted(set(m['run'] for m in z['metrics'])):
    # Only use a complete block belonging to this benchmark process.
    lines=log[log.index(tag)+1:]
    lines=lines[:next((i for i,line in enumerate(lines) if re.fullmatch(r'[a-z0-9-]+',line)),len(lines))]
    timings=[]
    for line in lines:
        if 'prompt eval time =' in line:
            ms=float(line.split('=')[1].split()[0])
        if line.startswith('FILL10 '):
            _,name,n,k=line.split()
            assert name==tag and int(n)==(len(timings)+1)*1024 and ms>0
            timings.append((int(k),ms))
            ms=None
    assert len(timings)==16
    row=checks[tag]={}
    for depth in (8192,16384):
        part=timings[:depth//1024]
        row[depth]=dict(fill_s=sum(x[1] for x in part)/1000,fill_tokens=sum(x[0] for x in part))
    if not tag.startswith('fase12-'):continue
    layers={}
    for l,t,v,n in re.findall(r'P12 allocate layer=(\d+) K=(\S+) V=(\S+) bytes=(\d+)','\n'.join(lines)):
        i=int(l)
        assert i not in layers and 0<=i<28
        assert t==v==('q8_0' if 4<=i<24 and i%4!=0 else 'f16')
        assert int(n)==16640*2*(544 if t=='q8_0' else 1024)
        layers[i]=(t,int(n))
    assert len(layers)==28
    row['kv_MiB']=sum(n for _,n in layers.values())/2**20
    captures=re.findall(r'P12 depth=(\d+) layer=(\d+) kv=(\S+) tiles=(\d+)/(\d+)','\n'.join(lines))
    assert len(captures)==56
    for d in (8192,16384):
        selected={}
        for padded,l,t,a,b in captures:
            if (int(padded)>12288)!=(d>12288):continue
            i=int(l)
            assert i not in selected and t==layers[i][0] and int(b)*128==int(padded)
            assert 0<int(a)<=int(b)
            if 'focus' in tag:assert int(a)==(30 if t=='q8_0' else int(b))
            if 'dense' in tag:assert a==b
            selected[i]=(int(a),int(b))
        assert len(selected)==28
        row[d].update(selected_tiles=sum(a for a,b in selected.values()),
           total_tiles=sum(b for a,b in selected.values()),
           selected_MiB=sum(layers[i][1]*a/130 for i,(a,b) in selected.items())/2**20)
    if 'focus' in tag:
        for d in (8192,16384):
            assert lines.count('P12 ranks updated n='+str(d))>=11
tests=(o/'checks/validation-full.txt').read_text().splitlines()[1:]
assert len(tests)==48
v=[s.split() for s in tests]
assert {(a,int(b),int(c),int(d)) for a,b,c,d,*_ in v}=={(a,b,c,d) for a in ('f16','q8_0') for b in (8192,16384) for c in range(1,4) for d in range(1,5)}
assert all(0<=float(r[-1])<=1e-5 for r in v)
assert all(x['mode_before']==x['mode_used']==x['mode_after'] for x in csv.DictReader((o/'driver/conditions.csv').open()))
result=dict(runs=checks,values=sum(int(r[-2]) for r in v),max_abs_error=max(float(r[-1]) for r in v))
(o/'controle.json').write_text(json.dumps(result,indent=2)+'\n')
for name in checks:
    print(name, *(round(checks[name][d]['fill_s'],3) for d in (8192,16384)))
