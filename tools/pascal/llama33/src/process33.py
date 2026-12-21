"""Check synchronized clocks, sampled process counters and output identities."""
from pathlib import Path
import csv,statistics as st,json
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def identity(root,tag):
    name='raw/'+tag+'.jsonl'
    before=root.parent.parent/'extra' if root.name=='extra' else root.parent
    def rows(p):return list(map(json.loads,(p/name).read_text().splitlines()))
    checks='checks/'+tag+'.requests'
    assert (root/checks).read_bytes()==(before/checks).read_bytes()
    after=rows(root)
    for a,b in zip(rows(before),after,strict=True):
        for k in ('prompt_digest','text','usage','stop','depth','name','limit','tag'):
            assert a[k]==b[k],(tag,k)
    return after
def monitor(folder,tag):
    root=folder/'driver'
    rr=identity(folder,tag)
    windows=[list(map(int,l.split())) for l in (root/(tag+'.windows')).read_text().splitlines()]
    assert len(windows)==len(rr)>0
    assert all(a<b and abs((b-a)*1e-9-r['wall'])<1e-7 for (a,b),r in zip(windows,rr))
    assert all(a[1]<=b[0] for a,b in zip(windows,windows[1:]))
    g=csvrows(root/(tag+'.process.csv'))
    ts=[int(r['time_ns']) for r in g]
    assert ts and ts[0]<windows[0][0] and ts[-1]>=windows[-1][1]-2_000_000_000
    assert all(0<=b-a<=3e9 for a,b in zip(ts,ts[1:]))
    assert all(r['group'] in ('desktop','server','teams','firefox','other') for r in g)
    for r in g:
        for k in ('sm_pct','mem_pct','enc_pct','dec_pct','fb_MiB'):
            assert r[k]=='-' or 0<=int(r[k])<=(8192 if k=='fb_MiB' else 100)
    teams=[r for r in g if r['group']=='teams']
    server=[r for r in g if r['group']=='server']
    def vals(rows,k):return [int(r[k]) for r in rows if r[k]!='-']
    assert server and max(vals(server,'fb_MiB'))>2000
    fb=vals(teams,'fb_MiB')
    sm=vals(teams,'sm_pct')
    samples=csvrows(root/'sensors.csv')
    sensors=[r for r in samples if r['run']==tag]
    cond,=[r for r in csvrows(root/'conditions.csv') if r['run']==tag]
    tt=[float(r['s']) for r in sensors]
    assert tt[0]<1 and 0<=float(cond['wall_s'])-tt[-1]<3 and all(0<b-a<=2 for a,b in zip(tt,tt[1:]))
    assert all(0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in sensors)
    observed=0
    tasks=[]
    for (a,b),r in zip(windows,rr,strict=True):
        if r.get('stage')=='audit':continue
        matched=[x for x in teams if a<=int(x['time_ns'])<=b]
        tail=[x for x in teams if a<=int(x['time_ns'])<=b+1_200_000_000]
        observed+=bool(matched)
        tasks.append(dict(depth=r['depth'],task=r['name'],tokens=r['usage']['completion_tokens'],
            speed=r['usage']['completion_tokens']/r['wall'],start_ns=a,end_ns=b,
            first_ms=1000*r['deltas'][0],samples=len(matched),teams_fb=max(vals(matched,'fb_MiB'),default=None),
            teams_sm=max(vals(matched,'sm_pct'),default=None),teams_sm_plus=max(vals(tail,'sm_pct'),default=None)))
    return dict(teams_min=min(fb,default=None),teams_max=max(fb,default=None),teams_sm_max=max(sm,default=None),
        tasks=tasks,samples=len(fb),sm_samples=len(sm),requests_sampled=observed,first=sensors[0]['local'],last=sensors[-1]['local'],
        begin=int(sensors[0]['free_MiB']),free=min(int(r['free_MiB']) for r in sensors),
        temp=max(int(r['temp_C']) for r in sensors),thermal_us=int(cond['thermal_us']))
