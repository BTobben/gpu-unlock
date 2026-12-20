"""Recompute the proof of exactness and useful bandwidth for selected kernels."""
from pathlib import Path
import math,csv,statistics as st
def compare(o):
    def records(path):
        with (o/path).open() as f:return list(csv.DictReader(f))
    for root,name in [('micro','micro32'),('head','head32')]:
        runs=records(root+'/driver/conditions.csv')
        sensors=records(root+'/driver/sensors.csv')
        assert len(runs)==1 and runs[0]['run']==name and sensors
        assert all(r['run']==name and 0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in sensors)
        assert runs[0]['mode_used']==runs[0]['mode_before']==runs[0]['mode_after']
    attn=records('micro/checks/micro32.csv')
    assert [(int(r['depth']),int(r['variant'])) for r in attn]==[(d,v) for d in (8448,16640) for v in range(11)]
    for r in attn:
        assert r['queries']=='1' and r['splits']=='15' and r['floats']=='4096'
        assert 0<float(r['min_us'])<=float(r['median_us'])<=float(r['max_us'])<100000
        assert 0<=float(r['max_abs'])<1e10 and 0<=int(r['unequal'])<=4096
        assert r['identical'] in ('0','1') and (r['identical']=='1')==(int(r['unequal'])==float(r['max_abs'])==0)
        if int(r['variant']) not in (5,9,10):assert r['identical']=='1'
    results={}
    for depth,choice in ((8448,2),(16640,4)):
        rows=[r for r in attn if int(r['depth'])==depth]
        a,b=[float(rows[i]['median_us']) for i in (0,choice)]
        results[str(depth)]=dict(variant=choice,reference_us=a,selected_us=b,gb_s=depth*4096/b/1000,
            ref_gb_s=depth*4096/a/1000,invalid=[int(r['variant']) for r in rows if r['identical']=='0'])
    head=records('head/checks/head32.csv')
    names={'native','p31'}|{f'{n}-{g}-true' for n in (4,32) for g in (1,2,4,8)}|{f'32-{g}-false' for g in (1,2,4)}
    assert len(head)==23*len(names) and {r['variant'] for r in head}==names
    values={}
    for name in sorted(names):
        rows=[r for r in head if r['variant']==name]
        assert [int(r['round']) for r in rows]==list(range(23))
        for r in rows:
            assert (r['type'],r['blocks'],r['rows'],r['tokens'])==('Q6_K','10','248320','1')
            assert 0<float(r['us'])<1e5 and abs(float(r['GBs'])*float(r['us'])-521472)<1
        values[name]=[float(r['us']) for r in rows]
    results['head']={name:dict(median_us=st.median(v),gb_s=521472/st.median(v),
                         faster=sum(a<b for a,b in zip(v,values['p31'],strict=True))) for name,v in values.items()}
    return results
