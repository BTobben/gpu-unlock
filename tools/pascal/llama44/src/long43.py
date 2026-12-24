"""Audit one 192-token continuation at each depth. Compare to a fresh stock run."""
import os,hashlib,sys,json
from pathlib import Path
import numpy as np
root=Path(os.environ['O'])
tag=sys.argv[1]
def rows(t):return list(map(json.loads,(root/'raw'/(t+'.jsonl')).read_bytes().splitlines()))
stock='q4-stock-chat-wide-long-clean'
raw=rows(tag)
vocab=json.loads((root.parent/'reference/checks/q4.json').read_text())['meta'][0]['vocab']
assert len(raw)==6
path=Path(tag+'.f32')
checks=[]
with path.open('rb') as f:
    for x,y in zip(raw,rows(stock),strict=True):
        assert all(x[k]==y[k] for k in ('depth','stage','name','prompt_digest','limit','text','stop'))
        assert x['usage']['completion_tokens']==y['usage']['completion_tokens']==192
        if x['stage']!='audit':continue
        n=vocab*x['usage']['completion_tokens']
        b=f.read(4*n)
        assert len(b)==4*n and np.isfinite(np.frombuffer(b,dtype='<f4')).all()
        checks.append(dict(depth=x['depth'],scores=n,sha256=hashlib.sha256(b).hexdigest()))
    assert not f.read(1) and len(checks)==2
if tag!=stock:assert checks==json.loads((root/'checks'/(stock+'.scores.json')).read_text())
(root/'checks'/(tag+'.scores.json')).write_text(json.dumps(checks,indent=2)+'\n')
print(tag,'verified',sum(d['scores'] for d in checks),flush=True)
path.unlink()
