"""Audit the extra set independently of speed and without using generated answers as hints."""
if not __debug__:
    raise SystemExit('Integrity checks require Python without -O')
from pathlib import Path
import os,hashlib,json,sys
o=Path(os.environ['O'])/'integrity'
def rows(t):
    x=[json.loads(l)for l in (o/(t+'.jsonl')).read_text().splitlines()]
    assert [(r['depth'],r['name'])for r in x]==[(250,'de'),(510,'fr'),(1020,'copy')]
    for r in x:
        assert len(r['ids'])==r['timings']['predicted_n']>6
        assert r['depth']==r['timings']['prompt_n']+r['timings']['cache_n']
    return x
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
standard=rows('stock')
report={}
for tag in ['stock','pick','replay','select','hybrid']:
    items=rows(tag)
    fields=('name','depth','query','prompt_digest','text','ids')
    ok=all(a[k]==b[k] for a,b in zip(items,standard,strict=True)for k in fields)
    n=sum(len(v['ids']) for v in items)
    if '--audit' in sys.argv:
        path=Path(tag+'-test.f32')
        assert path.stat().st_size==n*152064*4
        sha=digest(path)
    else:sha=json.loads((o/'scores.json').read_text())[tag]['sha256']
    report[tag]=dict(identical_answers=ok,rows=n,scores=n*152064,sha256=sha,equal=ok and (tag=='stock' or sha==report['stock']['sha256']))
    print(tag,n,report[tag]['equal'])
if '--audit' in sys.argv:(o/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
else:assert report==json.loads((o/'scores.json').read_text())
assert all(r['equal'] for r in report.values())
