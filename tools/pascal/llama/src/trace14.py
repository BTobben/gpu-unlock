"""Audit sampler inputs before scratch cleanup. One digest per request."""
if not __debug__:
    raise SystemExit('Integrity checks require Python without -O')
import os,sys,json,hashlib
import numpy as np
from pathlib import Path
o=Path(os.environ['O'])
def schedule(tag):
    rows=[json.loads(s) for s in (o/'raw'/(tag+'.jsonl')).read_text().splitlines()]
    pos=0
    for i,r in enumerate(rows):
        while pos<r['depth']:
            pos+=1024
            yield f'fill-{pos}',1
        yield f"{i}-{pos}-{r['name']}",r['timings']['predicted_n']
def read(tag):
    p=Path(tag+'.f32')
    n=sum(v for _,v in schedule(tag))
    assert p.stat().st_size==n*152064*4,(tag,n,p.stat().st_size/(152064*4))
    with p.open('rb') as f:
        for name,l in schedule(tag):
            yield name,f.read(152064*4*l)
def check(tag):
    h=hashlib.sha256()
    out=[]
    for (name,data),(refname,base) in zip(read(tag),read('stock'),strict=True):
        assert name==refname
        h.update(data)
        u=np.frombuffer(data,dtype='<u4').reshape(-1,152064)
        v=np.frombuffer(base,dtype='<u4').reshape(-1,152064)
        assert np.isfinite(u.view('<f4')).all()
        same=np.all(u[:min(len(u),len(v))]==v[:min(len(u),len(v))],axis=1)
        # For different answers compare magnitudes only at the first position:
        # the supplied prompt is then identical for all variants.
        left=u[0].view('<f4');right=v[0].view('<f4')
        out.append(dict(request=name,rows=len(u),identical_rows=int(same.sum()),equal=data==base,
            first_equal=bool(same[0]),first_max_abs=float(np.max(np.abs(left-right))),
            first_top1_equal=bool(left.argmax()==right.argmax()),
            sha256=hashlib.sha256(data).hexdigest()))
    n=sum(m['rows'] for m in out)
    res=dict(tag=tag,sha256=h.hexdigest(),finite=True,rows=n,scores=n*152064,
        identical_rows=sum(m['identical_rows'] for m in out),equal=all(m['equal'] for m in out),requests=out)
    tasks=[a for a in out if not a['request'].startswith(('0-','fill-'))]
    assert len(tasks)==27
    res['first']={'tasks':len(tasks),'identical':sum(a['first_equal'] for a in tasks),
        'same_argmax':sum(a['first_top1_equal'] for a in tasks),'max_abs':max(a['first_max_abs'] for a in tasks)}
    print(res['first'])
    print(tag,n,res['identical_rows'],res['equal'],h.hexdigest())
    (o/'checks'/(tag+'.trace.json')).write_text(json.dumps(res,indent=2)+'\n')
    if not res['equal']:raise SystemExit('precision failure')
for tag in sys.argv[1:]:check(tag)
