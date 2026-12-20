"""Recompute rates from lengths and times. Never add draft tokens to throughput."""
import collections,csv,json,os,statistics
from pathlib import Path
o=Path(os.environ['O'])
data={p.stem:[json.loads(s) for s in p.read_text().splitlines()] for path in ('raw','repeat') for p in (o/path).glob('*.jsonl')}
ref=data['fase12']
def same(x,y):return x['text']==y['text'] and x.get('ids')==y.get('ids')
def correct(r):return r['text'].strip(' .!\n').casefold()==r['expected'].casefold()
def combine(pairs):
    x=[r for r,b in pairs]
    timed=sum(len(r['ids'])-1 for r in x)
    def total(k):return sum(r['timings'].get(k,0) for r in x)
    n=total('draft_n');a=total('draft_n_accepted')
    return dict(records=len(x),tokens=timed,tps=timed*1000/total('predicted_ms'),wall_tps=(timed+len(x))/sum(r['wall'] for r in x),
        low=min(r['rate'] for r in x),high=max(r['rate'] for r in x),draft=n,accepted=a,hit=a/n if n else None,
        same=sum(same(r,b) for r,b in pairs),divergence=[dict(name=r['name'],common=next((i for i,(l,k) in enumerate(zip(r['ids'],b['ids'])) if l!=k),min(len(r['ids']),len(b['ids'])))) for r,b in pairs if not same(r,b)])
def section(tags,d):
    items=[(x,y) for tag in tags for x,y in zip(data[tag],ref) if x['depth']==d]
    writes=[(x,y) for x,y in items if 'ids' in x]
    answers=[(x,y) for x,y in items if 'expected' in x]
    out={name:combine([(x,y) for x,y in writes if x['name'] in keys]) for name,keys in [('old',('nl','verhaal','brief')),('new',('water','night')),('all',('nl','verhaal','brief','water','night'))]}
    for kind in ('qa','extra'):
        q=[(x,y) for x,y in answers if x['name']==kind]
        out[kind]=dict(count=len(q),correct=sum(correct(x) for x,y in q),same=sum(same(x,y) for x,y in q),
          errors=[(x['query'],x['expected'],x['text']) for x,y in q if not correct(x)])
    return out
for tag,rows in sorted(data.items()):
    assert len(rows)==len(ref)==28 and rows[0]['timings']['predicted_n']==16 and rows[0]['depth']==0
    for x,y in zip(rows[1:],ref[1:]):
        for key in ('depth','name','prompt_digest','query','expected'):assert x.get(key)==y.get(key),(tag,key)
        t=x['timings']
        assert t['prompt_n']+t['cache_n']==x['depth'] in (8192,16384)
        if 'ids' in x:
            assert len(x['ids'])==t['predicted_n']==128 and x['prompt_n']==x['depth']
            assert abs(127000/t['predicted_ms']-x['rate'])<1e-5
        else:assert x['ok']==correct(x)
    for d in (8192,16384):
        subset=[x for x in rows if x['depth']==d]
        assert [x['name'] for x in subset]==['nl','verhaal','brief','water','night']+['qa']*7+['extra']*(3 if d==16384 else 0)
byrun={tag:{d:section([tag],d) for d in (8192,16384)} for tag in sorted(data)}
pooled={}
for tag in sorted(k for k in data if not k.endswith('-repeat')):
    tags=[k for k in (tag,tag+'-repeat') if k in data]
    pooled[tag]={}
    for d in (8192,16384):
        z=pooled[tag][d]=section(tags,d)
        z['runs']=len(tags)
        if len(tags)==2:z['repeat_equal']=all(same(x,y) for x,y in zip(data[tags[0]],data[tags[1]]) if x['depth']==d)
for tag,row in pooled.items():
    for d,z in row.items():
        for group in ('old','new','all'):
            for refname in ('stock','fase12'):
                if refname in pooled:z[group]['vs_'+refname]=100*(z[group]['tps']/pooled[refname][d][group]['tps']-1)
        print(tag,d,*(round(z[k]['tps'],3) for k in ('old','new','all')),round(z['all']['wall_tps'],3),z['all']['same'],z['qa']['correct'],z['extra']['correct'],z['all']['accepted'],z['all']['draft'])
samples=list(csv.DictReader((o/'driver/sensors.csv').open()))
telemetry={k:dict(max_temp=max(int(x['temp_C']) for x in samples if x['run']==k),min_free=min(int(x['free_MiB']) for x in samples if x['run']==k)) for k in sorted(set(x['run'] for x in samples))}
timings={}
if (o/'checks/columns.txt').exists():
    values=[l.split() for l in (o/'checks/columns.txt').read_text().splitlines()[1:]]
    assert len(values)==180 and all(v[5]=='1' for v in values)
    for n in (2,3,4):
        rows=[v for v in values if int(v[1])==n]
        assert len(rows)==60
        a,b=[statistics.median(float(v[i]) for v in rows) for i in (3,4)]
        timings[n]=dict(serial_us=a,joint_us=b,saving_pct=100*(1-b/a),wins=sum(float(v[4])<float(v[3]) for v in rows))
(o/'summary.json').write_text(json.dumps(dict(pooled=pooled,by_run=byrun,telemetry=telemetry,columns=timings),ensure_ascii=False,indent=2)+'\n')
