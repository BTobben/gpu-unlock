"""Verify all six permutations of the three variants on one selected model."""
from pathlib import Path
from statistics import mean
import json,itertools,sys,re,csv
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
key=sys.argv[2] if len(sys.argv)>2 else '1.5B-Q5'
model=json.loads(Path(__file__).with_name('models.json').read_text())[key][0]['name']
d=root/key/'check'
assert (d/'plan.txt').read_bytes()==(d.parent/'plan.txt').read_bytes()
modes=('stock','control','pascal')
tags=[]
rows=[]
log=(d/'dispatch.txt').read_text()
for i,seq in enumerate(itertools.permutations(modes),1):
    row={'pair':i,'order':' '.join(seq)}
    for m in seq:
        tag=f'{i}-{m}'
        tags.append(tag)
        pp,tg=json.loads((d/(tag+'.json')).read_text())
        for s in (pp,tg):
            assert s['build_commit']=='a902b6a89' and s['backends']=='CUDA' and s['gpu_info'].endswith('GTX 1070')
            assert Path(s['model_filename']).name==model
            assert s['n_gpu_layers']==99 and s['n_batch']==s['n_ubatch']==128 and s['n_threads']==8 and len(s['samples_ts'])==2
        assert pp['n_prompt']==128 and tg['n_gen']==64
        row[m]=tg['avg_ts']
    rows.append(row)
assert tags==re.findall(r'^[1-6]-(?:stock|control|pascal)$',log,re.M)
for tag,chunk in zip(tags,re.split(r'^[1-6]-(?:stock|control|pascal)$',log,flags=re.M)[1:]):
    if tag.endswith('stock'): assert 'K_PLAN' not in chunk
    else:
        vals=re.findall(r'q[0-9]+=(\d+)',chunk)
        assert len(vals) in (3,6) and (sum(map(int,vals))>0)==tag.endswith('pascal')
with (d/'tg64.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['pair','order',*modes]);w.writeheader();w.writerows(rows)
avg={m:mean(row[m] for row in rows) for m in modes}
print(avg)
for m in modes[:2]:
    print('vs',m,100*(avg['pascal']/avg[m]-1),'%',sum(row['pascal']>row[m] for row in rows),'of 6')
