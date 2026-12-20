"""Recompute paired generation speed, cache reuse, and output equivalence."""
from pathlib import Path
import json,os,csv
o=Path(os.environ['O'])
read=lambda f:[json.loads(s) for s in f.read_text().splitlines()]
data={f.stem:read(f) for f in (o/'raw').glob('*.jsonl')}
metrics=[];pairs=[];cache=[]
for tag,rows in sorted(data.items()):
    assert len(rows)>=7 and rows[0]['timings']['predicted_n']==16
    for d in (8192,16384):
        subset=[x for x in rows if x['depth']==d and x['name']!='restore']
        assert [x['name'] for x in subset]==['nl','verhaal','brief']
        for x in subset:
            t=x['timings']
            assert x['prompt_n']==d==t['prompt_n']+t['cache_n']
            assert t['predicted_n']==len(x['ids'])==128 and abs(x['rate']-127000/t['predicted_ms'])<1e-5
            ref=next(y for y in data['fase10-longonly'] if (y['depth'],y['name'])==(d,x['name']))
            assert x['prompt_digest']==ref['prompt_digest']
            same=x['ids']==ref['ids']
            n=next((i for i,(a,b) in enumerate(zip(x['ids'],ref['ids'])) if a!=b),128)
            pairs.append(dict(run=tag,depth=d,name=x['name'],tps=x['rate'],same_as_10=same,common_tokens=n))
        def total(k):return sum(x['timings'].get(k,0) for x in subset)
        row=dict(run=tag,depth=d,tps=381000/total('predicted_ms'),wall_tps=384/sum(x['wall'] for x in subset),
                 drafts=total('draft_n'),accepted=total('draft_n_accepted'),min_tps=min(x['rate'] for x in subset),max_tps=max(x['rate'] for x in subset))
        metrics.append(row)
        for x in rows:
            if x['name']=='restore' and x['depth']==d:
                t=x['timings'];assert t['prompt_n']+t['cache_n']==d and t['cache_n']>d*.95
                cache.append(dict(run=tag,depth=d,cached=t['cache_n'],fresh=t['prompt_n'],switch_ms=x['elapsed_switch_ms'],back_ms=x['elapsed_back_ms']))
for r in metrics:
    for label,tag in [('vs_stock','stock-longonly'),('vs_10','fase10-longonly')]:
        b=next(y for y in metrics if y['run']==tag and y['depth']==r['depth'])
        r[label]=100*(r['tps']/b['tps']-1)
    print(r['run'],r['depth'],*(round(r[k],3) for k in ['tps','wall_tps','vs_stock','vs_10','min_tps','max_tps','accepted','drafts']))
samples=list(csv.DictReader((o/'driver/sensors.csv').open()))
telemetry={k:dict(max_temp=max(int(x['temp_C']) for x in samples if x['run']==k),min_free=min(int(x['free_MiB']) for x in samples if x['run']==k)) for k in sorted(set(x['run'] for x in samples))}
(o/'summary.json').write_text(json.dumps(dict(metrics=metrics,cache=cache,pairs=pairs,telemetry=telemetry),indent=2)+'\n')
