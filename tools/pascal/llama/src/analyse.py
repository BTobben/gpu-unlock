"""Recompute rates and controls. Compare two contiguous windows per depth."""
from pathlib import Path
import math,csv,statistics as st,sys,re,json
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def data(p):
    with (o/p).open() as f:return list(csv.DictReader(f))
def write(p,rr):
    if not rr:return
    with (o/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
def pct(x,y):return round((x/y-1)*100,3)
results=[];checks=[]
def compare(test,control,r):
    assert len(control)==len(r)
    for a,b in zip(control,r):
        assert a.get('position')==b.get('position') and a.get('target')==b.get('target')
        assert math.isfinite(float(b['nll']))
    checks.append(dict(test=test,n=len(r),same_top1=sum(a['top1']==b['top1'] for a,b in zip(control,r)),
                       same_hash=sum(a['logits_hash']==b['logits_hash'] for a,b in zip(control,r)),
                       mean_abs_nll_diff=st.mean(abs(float(a['nll'])-float(b['nll'])) for a,b in zip(control,r))))
def row(test,kv,d,method):
    v=d['phase7']
    results.append(dict(test=test,cache=kv,method=method,**{k:round(x,6) for k,x in d.items()},
        pct_vs_cuda=pct(v,d['cuda']),pct_vs_phase6=pct(v,d['phase6'])))
for kv in ('f16','q8_0'):
    rr={}
    for w in ('cuda','phase6','phase7','vulkan_phase6'):
        path=o/'context'/((w if w!='vulkan_phase6' else 'vulkan')+'-'+kv+'.csv')
        if not path.exists():continue
        r=data(path)
        assert [int(x['position']) for x in r]==[8192,8256,16384,16448]
        assert all(int(x['tokens'])==64 and x['cache']==kv and int(x['ctx'])>=16512 for x in r)
        rr[w]=r
    if not all(w in rr for w in ('phase7','cuda','phase6')):continue
    for d in (8192,16384):
        t={w:128e9/sum(int(x['ns']) for x in r if int(x['depth'])==d) for w,r in rr.items()}
        row('depth'+str(d),kv,t,'128 tokens / total time')
    for w in ('phase6','phase7'):compare(w+'-'+kv,rr['cuda'],rr[w])
samples=[]
for i in range(1,4):
    for w in ('cuda','phase6','phase7'):
        f=o/'bench'/f'series-{i}-{w}.json'
        if not f.exists():continue
        for r in json.loads(f.read_text()):
            assert r['build_commit'].startswith('a902b6a89') and r['n_depth']==0 and r['type_k']==r['type_v']=='f16'
            for ns in r['samples_ns']:samples.append(dict(backend=w,round=i,tokens=r['n_gen'],ns=ns,tps=r['n_gen']*1e9/ns))
if samples:
    write('samples.csv',samples)
    for n in (64,256):
        d={w:[r['tps'] for r in samples if r['tokens']==n and r['backend']==w] for w in ('cuda','phase6','phase7')}
        if all(len(x)==3 for x in d.values()):
            row('tg'+str(n),'f16',{w:st.median(r) for w,r in d.items()},'median 3 runs')
if results:
    for r in results:r.setdefault('vulkan_phase6','')
    write('rates.csv',results)
for w in ('phase6','phase7'):
    if (o/'checks'/(w+'.csv')).exists() and (o/'checks/cuda.csv').exists():
        compare('fixed-'+w,data('checks/cuda.csv'),data('checks/'+w+'.csv'))
write('checks/comparison.csv',checks)
log=(o/'checks/runtime.txt').read_text()
attn=[]
for kv in ['f16','q8_0']:
    key='\nphase7-'+kv+'\n'
    if key not in log:continue
    group=log.split(key)[1].split('P7 attention calls=')[0]
    for depth in (8192,16384):
        r=[list(map(float,x.split()[3:])) for x in group.splitlines() if x.startswith(f'P7 verify {depth} ')]
        assert len(r)==28
        attn.append(dict(cache=kv,depth=depth,layers=len(r),max_abs=max(x[0] for x in r),
          rmse=math.sqrt(sum(x[1] for x in r)/(3584*len(r))),relative_l2=math.sqrt(sum(x[1] for x in r)/sum(x[2] for x in r))))
write('checks/attention.csv',attn)
for r in results:print(r)
