"""Audit sampler rows without altering the benchmark. Run before cleaning *.f32."""
if not __debug__:raise SystemExit('Python optimization disables checks')
from pathlib import Path
import numpy as np
import os,json,hashlib,sys,re
o=Path(os.environ['O'])
def trace(tag):
    model=tag.split('-')[0]
    stock=model+'-stock'+('-chat' if '-chat' in tag else '')
    if '-wide' in tag:stock+='-wide'
    if '-mix' in tag:stock+='-mix'
    if tag.endswith('-boundary'):stock+='-boundary'
    if tag.endswith('-fine'):stock+='-fine'
    log=(o/'checks/runtime.txt').read_text()
    part=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
    vocab=int(re.search(r'P20 vocab=(\d+)',part).group(1))
    assert vocab=={'q4':248320,'q2':248320}[model]
    req=list(map(json.loads,(o/'checks'/(tag+'.requests')).read_text().splitlines()))
    path=Path(tag+'.f32')
    expected=sum(r['generated'] for r in req)
    assert path.stat().st_size==expected*vocab*4,(path,path.stat().st_size,expected*vocab*4)
    sha=hashlib.sha256()
    checks=[]
    base=Path(stock+'.f32')
    with path.open('rb') as f,base.open('rb') as ref:
        for i,r in enumerate(req):
            n=r['generated']
            assert 0<n<=r['limit']
            if r['tokens'] is None:assert '-chat' in tag and r['limit'] in (16,32,64,128)
            else:assert n==len(r['tokens'])
            dig=hashlib.sha256()
            exact=0;worst=0.;first=None
            for j in range(0,n,8):
                size=min(8,n-j)*vocab*4
                a=f.read(size);b=ref.read(size)
                assert len(a)==size
                sha.update(a);dig.update(a)
                x=np.frombuffer(a,'<f4').reshape(-1,vocab)
                assert np.isfinite(x).all()
                if a==b:exact+=len(x)
                elif len(b)==size:
                    y=np.frombuffer(b,'<f4').reshape(-1,vocab)
                    ok=(x.view('<u4')==y.view('<u4')).all(axis=1)
                    exact+=int(ok.sum())
                    if first is None:first=j+int(np.flatnonzero(~ok)[0])
                    worst=max(worst,float(np.max(np.abs(x-y))))
            checks.append(dict(index=i,depth=r['depth'],prompt=r['digest'],rows=n,sha256=dig.hexdigest(),
                               equal_rows=exact,first_difference=first,max_abs=worst))
    total=sum(x['equal_rows'] for x in checks)
    summary=dict(tag=tag,vocab=vocab,rows=expected,scores=vocab*expected,equal_rows=total,finite=True,
        identical=total==expected and path.stat().st_size==base.stat().st_size,sha256=sha.hexdigest(),requests=checks)
    (o/'checks'/(tag+'.trace.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(tag,expected,total,summary['sha256'],summary['identical'])
    if not summary['identical']:raise SystemExit('Failed bit comparison '+tag)
for t in sys.argv[1:]:trace(t)
