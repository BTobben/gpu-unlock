"""Validate all vocabulary scores against the independent phase-33 stock replay."""
import os,hashlib,sys,json,math,struct
from pathlib import Path
import numpy as np
o=Path(os.environ['O'])
tag=sys.argv[1]
key,mode=tag.split('-')[:2]
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
a=rows(o/'raw'/(tag+'.jsonl'))
root=o.parent if o.name in ('ablation','repeat2','repeat3') else o
if o.name=='profile' and o.parent.name=='ablation':root=o.parent.parent
ref=json.loads((root/f'reference/checks/{key}.json').read_text())
# The template date changes the input for these two GGUFs. Require a new
# stock capture in the same run set, with the exact same prompt IDs.
today=key in ('llama1','smol3')
source=root if today else root/'reference'
base=key+'-stock-chat-wide-clean'
b=rows(source/'raw'/(base+'.jsonl'))
if today and mode!='stock':
    ref['checks']=json.loads((root/'checks'/(base+'.scores.json')).read_text())
assert ref['identical'] and len(a)==len(b)==14
assert rows(o/'checks'/(tag+'.requests'))==rows(source/'checks'/(base+'.requests'))
n=ref['meta'][0]['vocab']
path=Path(tag+'.f32')
checks=[]
with path.open('rb') as f:
    for x,y in zip(a,b,strict=True):
        for k in ('depth','stage','name','prompt_digest','limit','text','stop'):
            assert x[k]==y[k],(tag,k,x['name'],x['depth'],x['stage'])
        for k in ('total_tokens','prompt_tokens','completion_tokens'):assert x['usage'][k]==y['usage'][k]
        if x['stage']!='audit':continue
        count=x['usage']['completion_tokens']*n
        z=f.read(4*count)
        assert len(z)==4*count and np.isfinite(np.frombuffer(z,'<f4')).all()
        checks.append(dict(depth=x['depth'],name=x['name'],tokens=count//n,scores=count,sha256=hashlib.sha256(z).hexdigest()))
        if not (today and mode=='stock'):assert checks[-1]==ref['checks'][len(checks)-1],(tag,'logits',x['depth'],x['name'])
    assert not f.read(1) and len(checks)==6
    if not (today and mode=='stock'):assert checks==ref['checks']
(o/'checks'/(tag+'.scores.json')).write_text(json.dumps(checks,indent=2)+'\n')
print(tag,'exact',sum(d['scores'] for d in checks),flush=True)
path.unlink()
