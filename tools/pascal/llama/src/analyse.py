"""Recalculate throughput and exact matches, keeping QA outside all speed totals."""
from pathlib import Path
import os,json,csv,statistics,re,collections
o=Path(os.environ['O'])
data={f.stem:[json.loads(s) for s in f.read_text().splitlines()] for f in (o/'raw').glob('*.jsonl')}
for f in (o/'repeat').glob('*.jsonl'):
    assert f.stem.endswith('-repeat') and f.stem[:-7] in data
    data[f.stem]=[json.loads(line) for line in f.read_text().splitlines()]
metrics=[];pairs=[];qa=[];keys={};extra=[]
for tag,rows in sorted(data.items()):
    tests=[r for r in rows if r['name']=='extra']
    assert len(tests)==(3 if tag.endswith('-repeat') or tag in ('fase12-focus','fase12-fast','fase12-dense') else 0)
    for r in tests:
        assert r['depth']==16384==r['timings']['prompt_n']+r['timings']['cache_n']
        assert r['ok']==(r['text'].strip(' .!\n').casefold()==r['expected'].casefold())
        assert keys.setdefault((16384,r['query']),r['prompt_digest'])==r['prompt_digest']
        extra.append(dict(run=tag,**r))
    rows=[r for r in rows if r['name']!='extra']
    assert len(rows)==21 and rows[0]['timings']['predicted_n']==16 and rows[0]['depth']==0
    for d in (8192,16384):
        subset=[x for x in rows if x['depth']==d and x['name']!='qa']
        checks=[x for x in rows if x['depth']==d and x['name']=='qa']
        assert len({x['query'] for x in checks})==7
        assert [x['name'] for x in subset]==['nl','verhaal','brief'] and len(checks)==7
        for x in subset+checks:
            t=x['timings']
            assert d==t['prompt_n']+t['cache_n']
            key=(d,x.get('query',x['name']))
            assert keys.setdefault(key,x['prompt_digest'])==x['prompt_digest']
            if x['name']=='qa':
                assert x['ok']==(x['text'].strip(' .!\n').casefold()==x['expected'].casefold())
                qa.append(dict(run=tag,**{k:x[k] for k in ('depth','zone','field','position','expected','text','ok')}))
                continue
            assert x['prompt_n']==d and t['predicted_n']==len(x['ids'])<=128
            assert abs(x['rate']-(len(x['ids'])-1)*1000/t['predicted_ms'])<1e-5
            ref=next(y for y in data['fase11'] if (y['depth'],y['name'])==(d,x['name']))
            n=next((i for i,(a,b) in enumerate(zip(x['ids'],ref['ids'])) if a!=b),min(len(x['ids']),len(ref['ids'])))
            pairs.append(dict(run=tag,depth=d,name=x['name'],tps=x['rate'],same_as_11=x['ids']==ref['ids'],common_tokens=n))
        def total(k):return sum(x['timings'].get(k,0) for x in subset)
        n=total('predicted_n')
        row=dict(run=tag,depth=d,tokens=n,tps=(n-3)*1000/total('predicted_ms'),wall_tps=n/sum(x['wall'] for x in subset),
              drafts=total('draft_n'),accepted=total('draft_n_accepted'),min_tps=min(x['rate'] for x in subset),max_tps=max(x['rate'] for x in subset),
              exact=sum(x['ok'] for x in checks),by_zone={zone:sum(x['ok'] for x in checks if x['zone']==zone) for zone in ['begin','midden','eind','controle']})
        metrics.append(row)
for r in metrics:
    for label,tag in [('vs_stock','stock'),('vs_11','fase11')]:
        if r['run'].endswith('-repeat') and tag+'-repeat' in data:tag+='-repeat'
        b=next(y for y in metrics if y['run']==tag and y['depth']==r['depth'])
        r[label]=100*(r['tps']/b['tps']-1)
    print(r['run'],r['depth'],*(round(r[k],3) for k in ['tps','wall_tps','vs_stock','vs_11','exact','tokens','accepted','drafts']))
# Pool actual times, not rates. Only pool matched workloads.
pooled=[]
for tag in sorted(k for k in data if not k.endswith('-repeat')):
    tags=[k for k in (tag,tag+'-repeat') if k in data]
    for d in (8192,16384):
        subset=[x for k in tags for x in data[k] if x['depth']==d and x['name'] in ('brief','nl','verhaal')]
        assert all(len(x['ids'])==128 for x in subset)
        runs=[m for m in metrics if m['run'] in tags and m['depth']==d]
        exact=[m['exact'] for m in runs]
        n=sum(len(x['ids']) for x in subset)
        same=sum(x['ids']==y['ids'] for x,y in zip(subset[:3],subset[3:])) if len(tags)==2 else None
        qa_same=None
        if len(tags)==2:
            replies=[[x['text'] for x in data[k] if x['name']=='qa' and x['depth']==d] for k in tags]
            qa_same=sum(a==b for a,b in zip(*replies))
        pooled.append(dict(run=tag,depth=d,repetitions=len(tags),tokens=n,exact_per_run=exact,
            tps=(n-len(subset))*1000/sum(x['timings']['predicted_ms'] for x in subset),
            wall_tps=n/sum(x['wall'] for x in subset),identical_writing=same,identical_qa=qa_same))
for r in pooled:
    for label,tag in [('vs_stock','stock'),('vs_11','fase11')]:
        b=next(y for y in pooled if y['run']==tag and y['depth']==r['depth'])
        r[label]=100*(r['tps']/b['tps']-1)
samples=list(csv.DictReader((o/'driver/sensors.csv').open()))
telemetry={k:dict(max_temp=max(int(x['temp_C']) for x in samples if x['run']==k),min_free=min(int(x['free_MiB']) for x in samples if x['run']==k)) for k in sorted(set(x['run'] for x in samples))}
(o/'summary.json').write_text(json.dumps(dict(metrics=metrics,pooled=pooled,extra=extra,qa=qa,pairs=pairs,telemetry=telemetry),indent=2,ensure_ascii=False)+'\n')
