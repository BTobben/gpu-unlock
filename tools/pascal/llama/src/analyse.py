"""Recalculate the server measurements. Warm-up row is never scored."""
import json,os,statistics as st,csv
from pathlib import Path
from collections import defaultdict
base=Path(os.environ['O'])
data={}
for path in sorted((base/'raw').glob('*.jsonl')):
    rows=list(map(json.loads,path.read_text().splitlines()))
    warm=rows.pop(0)
    assert warm['timings']['predicted_n']==16 and warm['name']=='nl'
    if not rows:continue
    for r in rows:
        t=r['timings'];n=t['predicted_n']
        assert 1<n<=128 and abs((n-1)*1000/t['predicted_ms']-r['rate'])<1e-5
        if r.get('api'):
            assert r['prompt_n']==r['depth'] and r['usage']['completion_tokens']==n
            print('API',path.stem,r['depth'],r['name'],round(r['rate'],2))
        elif r['depth']:
            assert r['prompt_n']==r['depth'] and len(r['ids'])==n
        else:assert r['usage']['completion_tokens']==n
    data[path.stem]=[r for r in rows if not r.get('api')]
def total(rows):
    def sumt(k):return sum(r['timings'].get(k,0) for r in rows)
    n=sumt('predicted_n')
    drafts=sumt('draft_n');accepted=sumt('draft_n_accepted')
    return dict(answers=len(rows),tokens=n,tps=round(1000*(n-len(rows))/sumt('predicted_ms'),3),
        low=round(min(r['rate'] for r in rows),3),high=round(max(r['rate'] for r in rows),3),
        wall_tps=round(n/sum(r['wall'] for r in rows),3),drafts=drafts,accepted=accepted)
stats=[]
seen={}
for tag,rows in data.items():
    by=defaultdict(list)
    for r in rows:
        k=r['depth'],r['name']
        if k[0]:assert seen.setdefault(k,r['prompt_digest'])==r['prompt_digest']
        by[k[0]].append(r)
    for depth,rr in by.items():
        result=dict(run=tag,depth=depth,**total(rr))
        stats.append(result)
        print(*result.values())
(base/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
pairs=[]
for tag,rows in data.items():
    if not tag.startswith('fase10'):continue
    reference={(r['depth'],r['name']):r for r in data[tag.replace('fase10','stock')]}
    for r in rows:
        k=r['depth'],r['name']
        b=reference[k]
        assert b['timings']['predicted_n']==r['timings']['predicted_n']==128
        if k[0]==0:assert r['usage']['prompt_tokens']==b['usage']['prompt_tokens']
        pairs.append(dict(run=tag,depth=k[0],name=k[1],same_text=r['text']==b['text'],
            common_characters=len(os.path.commonprefix((b['text'],r['text']))),
            baseline_tps=b['rate'],phase10_tps=r['rate']))
(base/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
print('Identical texts',sum(p['same_text'] for p in pairs),'/',len(pairs))
