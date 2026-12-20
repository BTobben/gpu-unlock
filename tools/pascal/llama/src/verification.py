"""Final consistency checks on all published runs."""
from pathlib import Path
import csv,sys,json,subprocess as sp,statistics as st
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def rows(f):
    with (o/f).open() as fp:return list(csv.DictReader(fp))
sp.run(['sha256sum','-c','SHA256SUMS'],cwd=o/'linux-x64',check=True)
sets=json.loads((o/'src/models.json').read_text())
s=rows('results.csv');raw=rows('samples.csv');meta=rows('models.csv')
assert set(sets)=={x['model'] for x in meta}=={x['model'] for x in s}
assert len(s)==18 and len(raw)==sum(3*int(x['samples']) for x in s)
for k in sets:
    d=o/k
    main=k in ('7B-Q4','7B-Q5')
    group=[x for x in s if x['model']==k]
    assert len(group)==(5 if main else 1) and len(group)==len(set(x['test'] for x in group))
    assert json.loads((d/'weights.json').read_text())['total_layer_bytes']>0
    assert len(list(d.glob('*-phase5.json')))==(9 if main else 1)
    assert all(int(x['samples'])==((6 if main else 3) if x['test']=='tg64' else 3 if x['test']=='tg128' else 2) for x in group)
    for r in group:
        for m in ['stock','phase4','phase5']:
            vals=[float(x['tps']) for x in raw if x['model']==k and x['test']==r['test'] and x['version']==m]
            assert len(vals)==int(r['samples']) and abs(st.mean(vals)-float(r[m]))<.00001
    if main:
        assert (d/'text-stock.txt').read_bytes()==(d/'text-phase4.txt').read_bytes()==(d/'text-phase5.txt').read_bytes()
        assert len((d/'text-stock.txt').read_bytes())>60
        assert 'P5 restore' in (d/'dispatch.txt').read_text()
    assert len(rows(k+'/stock-quality.csv'))==48
    assert all((d/(m+'-quality.csv')).read_bytes()==(d/'stock-quality.csv').read_bytes() for m in ('phase4','phase5'))
    tune=rows(k+'/tune.csv')
    assert all(x['bit_equal']=='1' for x in tune if int(x['mode'])==0)
    assert all(int(x['bit_equal']) for x in rows(k+'/selection.csv') if x['selected']=='1')
print('OK',len(sets),'models or quantizations,',len(s),'comparisons,',len(raw),'samples')
