"""Recompute all tables from llama-bench timings, GPU events and greedy token logs."""
import csv,json,sys,statistics as st,math
from pathlib import Path
from collections import defaultdict
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def read(path):
    with (o/path).open() as f:return list(csv.DictReader(f))
def write(path,rows):
    if not rows:return
    with (o/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def j(f):return json.loads(f.read_bytes().decode(errors='replace'))
def pct(a,b):return round(100*(a/b-1),3)
def stats(a):return dict(n=len(a),median=round(st.median(a),5),lo=round(min(a),5),hi=round(max(a),5))
def prefix(a,b):return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
groups=defaultdict(list);samples=[]
for name in sorted((o/'bench').glob('*.json')):
    if name.stem.startswith('warm'):continue
    category,run,backend=name.stem.split('-')
    for r in j(name):
        assert r['build_commit'].startswith('a902b6a89') and r['n_depth']==r['n_prompt']==0 and r['type_k']==r['type_v']=='f16'
        assert r['n_gpu_layers']==99 and 'CUDA' in r['backends'] and r['model_size']==4425437184
        for ns in r['samples_ns']:
            speed=r['n_gen']*1e9/ns
            samples.append(dict(category=category,backend=backend,run=run,tokens=r['n_gen'],ns=ns,tps=speed))
            groups[(category,r['n_gen'],backend)].append(speed)
write('samples.csv',samples)
direct=[]
for key,ts in sorted(groups.items()):
    cat,n,w=key
    row=dict(test=cat,tokens=n,backend=w,**stats(ts))
    for other in ['cuda','phase7','ref','fuse']:
        a=groups.get((cat,n,other))
        row['delta_pct_'+other]=pct(st.median(ts),st.median(a)) if a else ''
    direct.append(row)
    if cat=='series':print('TG',n,w,row['median'],row['delta_pct_cuda'],row['delta_pct_phase7'])
write('generation.csv',direct)
if (o/'q6.csv').exists():
    data=read('q6.csv');assert len(data)==99
    qq=[]
    for i in range(9):
        r=sorted([x for x in data if int(x['mode'])==i],key=lambda x:int(x['trial']))
        assert [int(x['trial']) for x in r]==list(range(11))
        us=[float(x['us']) for x in r]
        if i==0:base=us
        qq.append(dict(mode=i,**stats(us),all_equal=all(int(x['bit_equal']) for x in r),
            delta_pct=pct(st.median(us),st.median(base)),wins=sum(a<b for a,b in zip(us,base))))
    write('head-us.csv',qq)
fixed=[]
for ref in ('phase7','cuda'):
    if not (o/('checks/'+ref+'.csv')).exists():continue
    a=read('checks/'+ref+'.csv')
    for p in sorted((o/'checks').glob('*.csv')):
        b=read(p)
        assert len(a)==len(b)==48 and all(x['target']==y['target'] and x['step']==y['step'] for x,y in zip(a,b))
        fixed.append(dict(reference=ref,variant=p.stem,steps=len(a),
            top1=sum(x['top1']==y['top1'] for x,y in zip(a,b)),
            hashes=sum(x['logits_hash']==y['logits_hash'] for x,y in zip(a,b)),
            mean_abs_nll_diff=st.mean(abs(float(x['nll'])-float(y['nll'])) for x,y in zip(a,b))))
write('fixed.csv',fixed)
spec=defaultdict(list);raw=[]
for f in sorted((o/'spec').glob('*.json')):
    task,i,w=f.stem.split('-');d=j(f);ids=d['ids']
    assert len(ids)==d['tokens']+d['eog']==d['accepted']+d['steps']+1 and d['accepted']<=d['proposed']
    assert math.isclose(d['tps'],(d['tokens']-1)/d['generation_s'],abs_tol=.00001)
    assert math.isclose(d['total_tps'],d['tokens']/(d['generation_s']+d['prefill_s']),abs_tol=.00001)
    item=dict(task=task,method=w,run=i,**{k:v for k,v in d.items() if k not in ('ids','text')})
    for base in ('p8','p7','cuda'):
        path=o/'spec'/f'{task}-1-{base}.json'
        seq=j(path)['ids'] if path.exists() else None
        item['prefix_'+base]=prefix(ids,seq) if seq else ''
        item['same_'+base]=int(ids==seq) if seq else ''
    raw.append(item);spec[task,w].append(item)
write('spec-runs.csv',raw)
rows=[]
for (task,w),rr in sorted(spec.items()):
    x=sum(r['proposed'] for r in rr);y=sum(r['accepted'] for r in rr)
    row=dict(task=task,method=w,**stats([r['tps'] for r in rr]),
             total_median=round(st.median(r['total_tps'] for r in rr),5),
             accepted=y,proposed=x,accept_pct=round(100*y/x,2) if x else '',
             same_p8=sum(r['same_p8']==1 for r in rr),same_p7=sum(r['same_p7']==1 for r in rr),same_cuda=sum(r['same_cuda']==1 for r in rr))
    for base in ('p8','p7','cuda'):
        ts=[r['tps'] for r in spec.get((task,base),[])]
        row['delta_pct_'+base]=pct(row['median'],st.median(ts)) if ts else ''
    print(task,w,row['median'],row['total_median'],row['accept_pct'],row['same_p8'],row['n'])
    rows.append(row)
write('spec-summary.csv',rows)
if (o/'driver/sensors.csv').exists():
    sensors=read('driver/sensors.csv');cond=read('driver/conditions.csv')
    print('peak C',max(int(x['temp_C']) for x in sensors),'min free MiB',min(int(x['free_MiB']) for x in sensors),
          'thermal us',sum(int(x['thermal_us']) for x in cond),'cap us',sum(int(x['cap_us']) for x in cond))
