"""Audit the first encounters separately from the benchmark to avoid timing logit copies."""
import os,hashlib,sys,json
from pathlib import Path
import numpy as np
root=Path(os.environ['O'])
tag='q4-p40-chat-wide-firstscore-clean'
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
raw=rows(root/'raw'/(tag+'.jsonl'))
stock=rows(root.parent/'raw/q4-stock-chat-wide-clean.jsonl')
ref=json.loads((root.parent/'reference/checks/q4.json').read_text())
assert len(raw)==len(stock)==14
path=Path(tag+'.f32')
checks=[]
with path.open('rb') as f:
    for x,y in zip(raw,stock,strict=True):
        assert all(x[k]==y[k] for k in ('depth','stage','name','prompt_digest','limit','text','stop'))
        if x['stage']=='second':continue
        n=ref['meta'][0]['vocab']*x['usage']['completion_tokens']
        b=f.read(4*n)
        assert len(b)==4*n and np.isfinite(np.frombuffer(b,dtype='<f4')).all()
        entry=dict(depth=x['depth'],name=x['name'],tokens=x['usage']['completion_tokens'],scores=n,sha256=hashlib.sha256(b).hexdigest())
        assert entry in ref['checks']
        checks.append(entry)
    assert not f.read(1) and len(checks)==10
(root/'checks'/(tag+'.scores.json')).write_text(json.dumps(checks,indent=2)+'\n')
print(tag,'exact',sum(d['scores'] for d in checks),flush=True)
path.unlink()
