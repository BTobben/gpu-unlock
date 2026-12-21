"""Read both actual FP32 files while present. No tolerance or rounding."""
from pathlib import Path
import hashlib,sys,os,re,json,math
import numpy as np
o=Path(os.environ['O'])
def compare(key,profile='portable'):
    assert profile in ('portable','p32','p33')
    tags=[key+'-'+p+'-chat-wide-clean' for p in ('stock',profile)]
    log=(o/'checks/runtime.txt').read_text()
    raw=[list(map(json.loads,(o/'raw'/(t+'.jsonl')).read_text().splitlines())) for t in tags]
    assert all(len(rr)==14 for rr in raw)
    meta=[]
    for tag in tags:
        part=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
        vocab=int(re.search(r'P20 vocab=(\d+)',part).group(1))
        assert 0<vocab<=400000
        off=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',part)
        assert len(off)==1 and off[0][0]==off[0][1],off
        meta.append(dict(tag=tag,vocab=vocab,layers=int(off[0][0]),sampler=len(re.findall(r'P23 sampler total=',part)),
                         prep=sum(map(int,re.findall(r'P33 prepared=(\d+)',part))),
                         prefix=sum(map(int,re.findall(r'P23 text hits=(\d+)',part)))))
    assert meta[0]['vocab']==vocab and meta[0]['layers']==meta[1]['layers']
    files=[Path(t+'.f32') for t in tags]
    checks=[]
    with files[0].open('rb') as f,files[1].open('rb') as g:
        for a,b in zip(*raw,strict=True):
            from usage33 import accounting
            assert accounting(a,profile!='portable')==accounting(b,profile!='portable')
            for k in ('depth','stage','name','prompt_digest','limit','text','stop'):
                assert a[k]==b[k],(key,k,a[k],b[k])
            if a['stage']!='audit':continue
            n=a['usage']['completion_tokens']
            x=f.read(n*vocab*4);y=g.read(n*vocab*4)
            assert x==y and len(x)==n*vocab*4 and np.isfinite(np.frombuffer(x,'<f4')).all(),(key,a['depth'],a['name'])
            checks.append(dict(depth=a['depth'],name=a['name'],tokens=n,sha256=hashlib.sha256(x).hexdigest(),scores=n*vocab))
        assert not f.read(1) and not g.read(1)
    result=dict(meta=meta,checks=checks,scores=sum(c['scores'] for c in checks),identical=True)
    name=key if profile=='portable' else key+'-'+profile
    (o/'checks'/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(key,result['scores'],meta[1],flush=True)
    files[1].unlink()
    if profile!='p32':files[0].unlink()
if __name__=='__main__':compare(*sys.argv[1:])
