"""Recompute rates from wall time. One median per prompt, equal work across tasks."""
from collections import defaultdict
from pathlib import Path
import csv,json,sys,statistics as st,math
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
tasks=['prompt','koffie','trein','brief','stad']
names={'s00':'Standaard direct','p00':'Fase 8 direct','sd1':'Standaard klein × 1','pd1':'Fase 8 klein × 1','pl1':'Fase 8 lokaal × 1','nd1':'Fase 9 klein × 1','nl3':'Fase 9 lokaal','na3':'Fase 9 hybride','sa3':'Standaard hybride','ng3':'Fase 9 NL','sg3':'Standaard NL','ng1':'Fase 9 NL max 1','nb3':'Fase 9 NL selectief','sb3':'Standaard NL selectief','nw3':'Fase 9 NL stabiel','sw3':'Standaard NL stabiel'}
def read(f):
    with (o/f).open() as h:return list(csv.DictReader(h))
def save(f,rows):
    if not rows:return
    with (o/f).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def j(p):return json.loads(p.read_bytes().decode(errors='replace'))
def pct(a,b):return round((a/b-1)*100,3)
def prefix(a,b):return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
def med(rr,k):return st.median(r[k] for r in rr)
def f(x):return round(x,6)
fixed=[];tms=defaultdict(list);hashes={}
for file in sorted((o/'checks').glob('fixed-*.csv')):
    _,i,w=file.stem.split('-')
    values=list(csv.reader(file.open()));assert len(values)==48
    for b,r,ms,h in values:
        tms[int(b),w].append(float(ms))
        hashes[w,i,b,r]=h
for n in range(1,5):
    sets=[tms[n,w] for w in ('stock','old','new')]
    if not all(sets):continue
    a,b,c=map(st.median,sets)
    same=sum(h==hashes.get(('old',i,width,r)) for (w,i,width,r),h in hashes.items() if w=='new' and int(width)==n)
    fixed.append(dict(width=n,stock_ms=f(a),phase8_ms=f(b),phase9_ms=f(c),time_saved_pct=-pct(c,b),hash_matches=same,n=len(sets[2])))
save('verification.csv',fixed)
samples=[];g=defaultdict(list)
for p in sorted((o/'raw').glob('*.json')):
    task,i,w=p.stem.split('-');d=j(p);ids=d['ids'];n=d['tokens']
    assert len(ids)==n+d['eog']==d['steps']+d['accepted']+1
    assert 0<=d['accepted']<=d['proposed']<=d['steps']*d['k']
    assert math.isclose(d['tps'],(n-1)/d['generation_s'],abs_tol=.00002)
    assert math.isclose(d['total_tps'],n/(d['prefill_s']+d['generation_s']),abs_tol=.00002)
    if 'widths' in d:
        assert sum(d['widths'])==d['steps'] and sum(i*v for i,v in enumerate(d['widths']))==d['proposed']
    if 'external' in d:assert d['external']+d['local']==d['proposed']
    item=dict(task=task,method=w,run=int(i),tokens=n,rate=d['tps'],total=d['total_tps'],prefill_s=d['prefill_s'],gen_s=d['generation_s'],
        draft_s=d['draft_s'],verify_s=d['verify_s'],steps=d['steps'],draft_calls=d['draft_calls'],proposed=d['proposed'],accepted=d['accepted'],
        rollbacks=d['rollbacks'],avg_step_ms=f(1000*d['verify_s']/d['steps']))
    for base in ('p00','s00'):
        path=o/'raw'/f'{task}-1-{base}.json'
        seq=j(path)['ids'] if path.exists() else None
        item['prefix_'+base]=prefix(ids,seq) if seq else ''
        item['equal_'+base]=int(ids==seq) if seq else ''
    samples.append(item);g[task,w].append(item)
save('runs.csv',samples)
detail=[];summary=[]
for w,label in names.items():
    rr=[]
    for task in tasks:
        v=g[task,w]
        if w=='s00' and task=='prompt' and len(v)>1:v=[x for x in v if x['run']==2]
        if not v:continue
        tokens=med(v,'tokens');assert all(x['tokens']==tokens for x in v)
        time=med(v,'gen_s')
        total=st.median(r['gen_s']+r['prefill_s'] for r in v)
        item=dict(method=w,task=task,n=len(v),tokens=tokens,rate=f((tokens-1)/time),low=min(x['rate'] for x in v),high=max(x['rate'] for x in v),
                  total_rate=f(tokens/total),gen_s=time,total_s=total,accepted=med(v,'accepted'),proposed=med(v,'proposed'),
                  same_as_phase8=sum(x['equal_p00']==1 for x in v),same_as_stock=sum(x['equal_s00']==1 for x in v))
        detail.append(item);rr.append(item)
    if len(rr)<5:continue
    nt=sum(r['tokens'] for r in rr)
    speed=(nt-5)/sum(r['gen_s'] for r in rr)
    total=nt/sum(r['total_s'] for r in rr)
    item=dict(method=w,label=label,**{r['task']:r['rate'] for r in rr},pooled=f(speed),including_prompt=f(total),
              over50=sum(r['rate']>=50 for r in rr),matched_phase8=sum(r['n']==r['same_as_phase8'] for r in rr))
    summary.append(item)
    print(w,*[round(item[x],2) for x in tasks],'=>',round(speed,2),round(total,2),item['over50'],item['matched_phase8'])
save('details.csv',detail);save('comparison.csv',summary)
sensors=read('driver/sensors.csv');cond=read('driver/conditions.csv')
print('processes',len(cond),'generations',len(samples),'max C',max(int(x['temp_C']) for x in sensors),
      'min free MiB',min(int(x['free_MiB']) for x in sensors),'thermal us',sum(int(x['thermal_us']) for x in cond),'cap us',sum(int(x['cap_us']) for x in cond))
holdout=['brood','markt','muziek']
extra=[]
for w in ('s00','p00','nw3'):
    records=[x for x in samples if x['method']==w and x['task'] in holdout]
    if len(records)!=3:continue
    tokens=sum(x['tokens'] for x in records)
    gen=sum(x['gen_s'] for x in records)
    elapsed=gen+sum(x['prefill_s'] for x in records)
    item=dict(method=w,**{x['task']:x['rate'] for x in records},pooled=f((tokens-3)/gen),including_prompt=f(tokens/elapsed),
        over50=sum(x['rate']>=50 for x in records),matched_phase8=sum(x['equal_p00']==1 for x in records))
    main=[r for r in detail if r['method']==w]
    if len(main)==5:
        item['all_eight']=f((tokens-3+sum(x['tokens']-1 for x in main))/(gen+sum(x['gen_s'] for x in main)))
        item['all_including_prompt']=f((tokens+sum(x['tokens'] for x in main))/(elapsed+sum(x['total_s'] for x in main)))
    extra.append(item)
save('holdout.csv',extra)
