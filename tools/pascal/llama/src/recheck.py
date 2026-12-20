"""Audit the warm-up, eight fills and five 8K writing tasks separately."""
import hashlib,json,os
from pathlib import Path
o=Path(os.environ['O'])
def rows(path):
    return [json.loads(v) for v in (o/path).read_text().splitlines()]
def analyse():
    x=rows('checks/recheck.jsonl')
    y=rows('raw/fast.jsonl')[:6]
    assert len(x)==len(y)==6
    for a,b in zip(x,y):
        for k in ('depth','name','prompt_digest','text','ids'):
            assert a.get(k)==b.get(k)
        for k in ('draft_n','draft_n_accepted','predicted_n'):
            assert a['timings'].get(k)==b['timings'].get(k)
    for r in x[1:]:
        assert r['depth']==r['timings']['prompt_n']+r['timings']['cache_n']==8192
        assert len(r['ids'])==r['timings']['predicted_n']==128
        assert abs(127000/r['timings']['predicted_ms']-r['rate'])<1e-5
    def metrics(v):
        return dict(tps=635000/sum(r['timings']['predicted_ms'] for r in v[1:]),
            rates={r['name']:r['rate'] for r in v[1:]})
    return dict(first=metrics(y),recheck=metrics(x))
def verify():
    summary=analyse()
    ref=json.loads((o/'checks/stock.trace.json').read_text())['requests'][:14]
    assert len(ref)==14 and sum(r['rows'] for r in ref)==664 and ref[-1]['request'].endswith('-night')
    hashes=[]
    with open('recheck.f32','rb') as f:
        for r in ref:
            h=hashlib.sha256(f.read(r['rows']*152064*4)).hexdigest()
            assert h==r['sha256']
            hashes.append(h)
        assert not f.read(1)
    summary.update(rows=664,sha256_per_request=hashes)
    (o/'checks/recheck.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['first'],summary['recheck'])
if __name__=='__main__':verify()
