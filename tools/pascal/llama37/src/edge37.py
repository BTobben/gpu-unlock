"""Full, byte-level logit replay for changed 8K/16K prompts; separate from timings."""
from pathlib import Path
import os,hashlib,sys,json
import numpy as np
from fine31 import offsets,transfer_offsets
from profile34 import OTHER
root=Path(os.environ['O'])
key=sys.argv[1]
vocab=json.loads((root.parent/'reference/checks'/(key+'.json')).read_text())['meta'][0]['vocab']
if key in OTHER:offsets=transfer_offsets
profile=sys.argv[2]
assert profile=='p37' or (key,profile) in (('q4','lean37'),('q7','pack37'))
a,b=[f'{key}-{p}-chat-fine' for p in ['stock',profile]]
def rows(p):return list(map(json.loads,(root/p).read_bytes().splitlines()))
ra,rb=[rows('checks/'+tag+'.requests') for tag in (a,b)]
assert ra==rb and len(ra)==1+16+2*len(offsets)
assert all(0<x['generated']<=x['limit'] for x in ra)
# Some GGUFs emit EOS early. Require each generated ID and compare the
# full logit vector even for EOS, using the stock request as the length.
assert [x['limit'] for x in ra]==[16]+2*([1]*8+[4]*len(offsets))
assert all(x['generated']==len(x['tokens']) for x in ra)
raw=[rows('raw/'+tag+'.jsonl') for tag in (a,b)]
for l,r in zip(*raw,strict=True):
    assert all(l[k]==r[k] for k in ('depth','offset','index','old','new','tokens','text'))
    assert r['cache']+r['fresh']==r['depth'] and r['cache']<=r['index']
paths=[Path(tag+'.f32') for tag in (a,b)]
sha=hashlib.sha256()
checks=[]
with paths[0].open('rb') as f,paths[1].open('rb') as g:
    for row in ra:
        count=row['generated']*vocab
        x=f.read(count*4);y=g.read(count*4)
        assert len(x)==count*4 and x==y and np.isfinite(np.frombuffer(x,dtype='<f4')).all(),(key,len(checks))
        sha.update(x)
        checks.append(dict(depth=row['depth'],input=row['digest'],scores=count,sha256=hashlib.sha256(x).hexdigest()))
    assert not f.read(1) and not g.read(1)
s=sum(c['scores'] for c in checks)
(root/'checks'/(key+'.json')).write_text(json.dumps(dict(scores=s,sha256=sha.hexdigest(),identical=True,checks=checks),indent=2)+'\n')
assert json.loads((root/'checks'/(key+'.json')).read_text())==json.loads((root.parent/'reference/edits'/(key+'.json')).read_text())
assert ra==rows('../reference/edits/'+a+'.requests')
print(key,'changed prompts, identical',s,flush=True)
paths[1].unlink()
if profile=='p37':paths[0].unlink()
