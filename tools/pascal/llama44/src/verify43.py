from pathlib import Path
import csv,hashlib,math,json,os,re,statistics as st,sys
from selection37 import SHAPES
from profile43 import KEYS,profiles
from branches41 import cases
from fine31 import offsets as wide
if not __debug__:raise SystemExit('Do not disable assertions')
root=Path(os.environ['O'])
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def metrics(q):
    def speed(r):return sum(x['usage']['completion_tokens'] for x in r)/sum(x['wall'] for x in r)
    rates=[speed([x]) for x in q]
    tt=[1000*x['deltas'][0] for x in q]
    return dict(api=speed(q),short=speed(q[::2]),medium=speed(q[1::2]),first=speed([x for x in q if x['stage']=='first']),repeat=speed([x for x in q if x['stage']=='second']),
        tt_first=st.median(1000*x['deltas'][0] for x in q if x['stage']=='first'),
        tt_repeat=st.median(1000*x['deltas'][0] for x in q if x['stage']=='second'),
        rates=rates,hits=sum(v>=50 for v in rates),ttft=st.median(tt),fresh=[x['timings']['prompt_n'] for x in q],
        prompt_ms=st.mean(x['timings']['prompt_ms'] for x in q),
        decode=decode(q),individual=[decode([x]) for x in q],hits60=sum(decode([x])>=60 for x in q))
def dispatch(part):
    def capture(p):return [list(map(int,x)) for x in re.findall(p,part)]
    def total(p):return sum(map(int,re.findall(p,part)))
    matrices=capture(r'P20 calls q4=(\d+) q6=(\d+) q8=(\d+) copies=(\d+) bytes=(\d+) skips=(\d+)')
    assert len(matrices)<=1
    q4,q6,q8,copies,packed,skip=matrices[0] if matrices else [0]*6
    assert 0<=skip<=copies and (not copies or packed>0)
    plans=capture(r'P31 base=(\d+) shared=(\d+) skip=(\d+) gpu=(\d+) refresh=(\d+)')
    return dict(q4=q4,q6=q6,q8=q8,copies=copies,packed=packed,skips=skip,plans=plans,
        attn=total(r'P(?:3[289]|42) depth=\d+ launches=(\d+)'),replays=total(r'P20 graphs target=\d+ captures=\d+ replays=(\d+)'),
        words=total(r'P22 tokenizer hits=(\d+)'),prefix=total(r'P23 text hits=(\d+)'),
        sampler=part.count('P23 sampler total='),gdn=total(r'P25 GDN split=(\d+)'),prepared=total(r'P33 prepared=(\d+)'))
def other_load(procs,windows):
    # pmon reports a rolling interval. Include samples up to one second
    # after each timed request. Sum within a sample, not across seconds.
    external={}
    for r in procs:
        t=int(r['time_ns'])
        if r['group']=='server' or not any(a<=t<=b+10**9 for a,b in windows[:4]+windows[7:11]):continue
        row=external.setdefault(r['clock'],[0,0,0])
        for i,k in enumerate(('sm_pct','mem_pct','fb_MiB')):
            if r[k]!='-':row[i]+=int(r[k])
    assert external
    return dict(samples=len(external),mean_sm=st.mean(x[0] for x in external.values()),sm=max(x[0] for x in external.values()),
        mem=max(x[1] for x in external.values()),fb=max(x[2] for x in external.values()))
def head(part,k,p,trace=False):
    label='P43' if p=='p43' else 'P37'
    assert ('P37 variant=' if p=='p43' else 'P43 variant=') not in part
    rec=re.findall(label+r' variant=(\w+) calls=(\d+) bytes=(\d+) tests=(\d+) floats=(\d+)',part)
    if p=='stock':
        assert not rec
        return None
    row,=rec
    data=dict(zip(('calls','bytes','tests','floats'),map(int,row[1:]),strict=True))
    data['variant']=row[0]
    _,rows=SHAPES[k]
    assert data['calls']>0 and data['bytes']==(521472000 if p=='p43' else 0)
    assert row[0]==('431' if p=='p43' else '2811') and data['floats']==rows*data['tests']
    if trace:assert 0<data['tests']<=3
    else:assert data['tests']==0
    return data
def backbone(part,k,p,trace=False):
    expected='P39' if k=='q4' and p!='stock' else 'P38'
    assert ('P38 direct=' if expected=='P39' else 'P39 direct=') not in part
    rec=re.findall(expected+r' direct=(\d+) checked=(\d+) floats=(\d+) copies=0',part)
    if p=='stock':
        assert not rec
        return None
    row,=rec
    data=dict(zip(('direct','checked','floats'),map(int,row),strict=True))
    assert data['direct']>0
    if trace:assert data['checked']>0 and data['floats']>0
    else:assert data['checked']==data['floats']==0
    return data
def server_memory(procs,windows):
    vals=[int(r['fb_MiB']) for r in procs if r['group']=='server' and r['fb_MiB']!='-'
          and any(a<=int(r['time_ns'])<=b for a,b in windows)]
    return max(vals,default=None)
def check41(part,profile,trace=False):
    found=re.findall(r'P41 direct=(\d+) checked=(\d+) floats=(\d+) copies=0',part)
    if profile=='stock':
        assert 'P41 ' not in part
        return {}
    row,=found
    launches,tests,floats=map(int,row)
    assert launches>0
    if trace:assert tests>0 and floats>0
    else:assert tests==floats==0
    result=dict(launches=launches,tests=tests,floats=floats)
    assert 'P41 saved=6 restored=8 bypass=0 bytes=105664512' in part
    assert re.findall(r'P41 (store|reuse) pos=(\d+)',part)==[(a,str(d-4)) for d in (8192,16384)
            for a in ('store','store','reuse','reuse','reuse','reuse','store')]
    m,=re.findall(r'P41 mmq=(\d+) verified=0',part)
    assert int(m)>0
    return dict(result,mmq=int(m),hits=8)

from bench43 import kernels,replay
def planes(part,p,trace=False):
    found=re.findall(r'P42 planes=(\d+) checked=(\d+) floats=(\d+) copies=(\d+) bytes=(\d+)',part)
    if p not in ('weights42','p42'):
        assert 'P42 ' not in part
        return None
    r,=found
    calls,n,f,c,b=map(int,r)
    assert c==24 and b==70778880 and calls>0
    if trace:assert n==24 and f==16*1024+8*2560
    else:assert n==f==0
    if p=='p42':
        a=re.findall(r'P42 depth=(\d+) launches=(\d+) captures=(\d+) verified=(\d+) misses=0 splits=15',part)
        assert [x[0] for x in a]==['8192','16384'] and all(int(x[1])>0 for x in a)
        assert 'P32 depth=' not in part
    else:assert 'P42 depth=' not in part
    return dict(calls=calls,tests=n,floats=f,copies=c,bytes=b)
def decode(q):
    for x in q:
        t=x['timings']
        assert t['predicted_n']>1 and 0<t['predicted_ms']<1000*x['wall']
        assert math.isclose(t['predicted_per_second'],1000*(t['predicted_n']-1)/t['predicted_ms'],rel_tol=1e-6)
    return 1000*sum(x['timings']['predicted_n']-1 for x in q)/sum(x['timings']['predicted_ms'] for x in q)
def lengthy(path):
    directory=path/'long'
    result={}
    runlog=(directory/'checks/runtime.txt').read_text()
    sensors=table(directory/'driver/sensors.csv')
    conditions=table(directory/'driver/conditions.csv')
    assert len(conditions)==4 and sensors and all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in sensors)
    for p in ('stock','p43','p42','p41'):
        tag=f'q4-{p}-chat-wide-long-clean'
        raw=rows(directory/'raw'/(tag+'.jsonl'))
        assert sum(x['run']==tag for x in conditions)==1 and any(x['run']==tag for x in sensors)
        assert rows(directory/'checks'/(tag+'.requests'))==rows(path/'checks/q4-stock-chat-wide-clean.requests')
        part=re.split(r'^q4-.*-clean$', ('\n'+runlog).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
        planes(part,p);head(part,"q4",p)
        assert re.findall(r'offloaded (\d+)/(\d+) layers to GPU',part)==[('33','33')]
        assert re.search(r'flash_attn\s*=\s*enabled',part)
        if p!='stock':assert dispatch(part)['replays']>0 and dispatch(part)['attn']>0
        windows=[tuple(map(int,line.split())) for line in (directory/'driver'/(tag+'.windows')).read_text().splitlines()]
        assert len(windows)==6
        for r,(a,b) in zip(raw,windows,strict=True):
            assert abs((b-a)/1e9-r['wall'])<1e-7 and r['wall']>=r['deltas'][-1]>0
        checks=read(directory/'checks'/(tag+'.scores.json'))
        if p=='stock':base=raw;expected=checks
        assert checks==expected and len(checks)==2
        assert [(r['depth'],r['stage']) for r in raw]==[(d,g) for d in (8192,16384) for g in ('first','second','audit')]
        for r,b in zip(raw,base,strict=True):
            assert all(r[k]==b[k] for k in ('depth','stage','name','prompt_digest','text','stop'))
            assert r['tag']==tag and r['name']=='long' and r['limit']==r['usage']['completion_tokens']==r['timings']['predicted_n']==192
            assert r['usage']['prompt_tokens']==r['depth']==r['timings']['prompt_n']+r['timings']['cache_n']
        result[p]={}
        for d,h in zip((8192,16384),checks,strict=True):
            q=[x for x in raw if x['depth']==d]
            assert len({(x['text'],x['prompt_digest']) for x in q})==1
            assert h['depth']==d and h['scores']==192*248320 and re.fullmatch('[a-f0-9]{64}',h['sha256'])
            result[p][str(d)]=dict(decode=decode(q[:2]),individual=[decode([x]) for x in q[:2]])
    return result
def check(path=root,partial=False):
    ref=(path.parent if path.name in ('repeat2','repeat3') else path)/'reference'
    result={}
    log=(path/'checks/runtime.txt').read_text()
    sensors=table(path/'driver/sensors.csv')
    runs=table(path/'driver/conditions.csv')
    expected=set()
    for k in KEYS:
        if partial and not (ref/'checks'/(k+'.json')).exists():continue
        reference=read(ref/'checks'/(k+'.json'))
        base=k+'-stock-chat-wide-clean'
        source=ref
        b=rows(source/'raw'/(base+'.jsonl'))
        assert reference['identical'] and len(b)==14
        assert [(x['depth'],x['stage'],x['name']) for x in b]==[(d,s,n) for d in (8192,16384)
            for s in ('first','second','audit') for n in (['kort','medium','code'] if s=='audit' else ['kort','medium'])]
        info=result[k]={}
        for p in profiles(k):
            tag=k+'-'+p+'-chat-wide-clean'
            expected.add(tag)
            scores=path/'checks'/(tag+'.scores.json')
            if partial and not scores.exists():continue
            checks=read(scores)
            assert checks==reference['checks'] and len(checks)==6
            warm=rows(path/'checks'/(tag+'.requests'))
            assert warm==rows(source/'checks'/(base+'.requests')) and [r['depth'] for r in warm]==list(range(1024,16385,1024))
            assert all(r['generated']==r['limit']==1 and re.fullmatch('[a-f0-9]{64}',r['digest']) for r in warm)
            raw=rows(path/'raw'/(tag+'.jsonl'))
            part=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
            m=reference['meta'][0]
            assert re.findall(r'P20 vocab=(\d+)',part)==[str(m['vocab'])]
            assert re.findall(r'offloaded (\d+)/(\d+) layers to GPU',part)==[(str(m['layers']),str(m['layers']))]
            assert re.search(r'flash_attn\s*=\s*enabled',part)
            assert 'P31 restore mismatch' not in part and 'P31 rejected' not in part
            f=dispatch(part)
            windows=[tuple(map(int,a.split())) for a in (path/'driver'/(tag+'.windows')).read_text().splitlines()]
            assert len(windows)==14 and all(a[1]<=z[0] for a,z in zip(windows,windows[1:]))
            for r,standard,(a,z) in zip(raw,b,windows,strict=True):
                for field in ('depth','stage','name','prompt_digest','limit','text','stop'):
                    assert r[field]==standard[field],(tag,field)
                assert r['tag']==tag and re.fullmatch('[a-f0-9]{64}',r['prompt_digest'])
                assert r['limit']==dict(kort=32,medium=64,code=96)[r['name']]
                t,u=r['timings'],r['usage']
                assert u['prompt_tokens']==t['prompt_n']+t['cache_n']==r['depth'] and min(t['cache_n'],t['prompt_n'])>0
                assert u['prompt_tokens_details']['cached_tokens']==t['cache_n']
                assert u['completion_tokens']==standard['usage']['completion_tokens']==t['predicted_n'] and 0<t['predicted_n']<=r['limit']
                assert u['total_tokens']==standard['usage']['total_tokens']==u['prompt_tokens']+u['completion_tokens']
                assert 0<t['prompt_ms']<=1000*r['deltas'][0]<=1000*r['deltas'][-1]<=1000*r['wall']
                assert all(math.isfinite(x) for x in r['deltas']) and r['deltas']==sorted(r['deltas'])
                assert 0<=t['predicted_ms']<=1000*r['wall']-t['prompt_ms']
                assert abs((z-a)/1e9-r['wall'])<1e-7
            for x,h in zip((r for r in raw if r['stage']=='audit'),checks,strict=True):
                assert (h['name'],h['depth'],h['tokens'])==(x['name'],x['depth'],x['usage']['completion_tokens'])
                assert re.fullmatch('[a-f0-9]{64}',h['sha256']) and h['scores']==h['tokens']*m['vocab']
            assert sum(h['scores'] for h in checks)==reference['scores']>0
            samples=[r for r in sensors if r['run']==tag]
            c,=[r for r in runs if r['run']==tag]
            ts=[float(r['s']) for r in samples]
            assert ts[0]<1 and all(0<b1-a1<=2 for a1,b1 in zip(ts,ts[1:])) and 0<=float(c['wall_s'])-ts[-1]<3
            assert all(0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in samples)
            assert c['mode_before']==c['mode_after']==c['mode_used']
            procs=table(path/'driver'/(tag+'.process.csv'))
            assert any(r['group']=='server' for r in procs)
            assert all(r['group'] in ('desktop','server','teams','firefox','other') for r in procs)
            assert c['backend']=='cuda' and c['connections']==c['wait']=='default'
            if p=='stock':assert not any(f.values())
            if p!='stock':
                assert f['replays']>0,(tag,f)
                assert f['plans'] and f['attn']>0 and f['gdn']>0,(tag,f)
            assert not f['q6']
            assert f['copies']==0
            f['matrix']=backbone(part,k,p)
            f['head']=head(part,k,p)
            f['phase41']=check41(part,p); f['planes']=planes(part,p)
            if p!='stock':
                assert 'P40 bypass' not in part and 'P40 rejected' not in part
                sequence=[v[2] for v in f['plans']]
                assert sequence==[75,75,124,124,124,124,73]*2,sequence
                for d in (8192,16384):
                    assert part.count(f'P40 restore prefix={d-4} checked=0')==4
                    assert part.count(f'P40 reused end={d-4}')==4
                    assert part.count(f'P40 save base={d-128} bytes=4063232')==3
            else:
                assert 'P40 ' not in part
            if f['plans']:
                assert len(f['plans'])==14
                for r,(start,shared,skip,gpu,refresh) in zip(raw,f['plans'],strict=True):
                    assert start==r['depth']-128 and (0<=skip<=shared or (skip==124 and p!='stock')) and start+skip==r['timings']['cache_n']
                    assert gpu in (0,1) and refresh in (0,1)
            y=info[p]=dict(scores=reference['scores'],layers=m['layers'],dispatch=f,thermal_us=int(c['thermal_us']),
                external=other_load(procs,windows),cap_us=int(c['cap_us']),brake_us=int(c['brake_us']),
                min_free=min(int(r['free_MiB']) for r in samples),peak=max(int(r['temp_C']) for r in samples),
                teams=max([int(r['fb_MiB']) for r in procs if r['group']=='teams' and r['fb_MiB']!='-'] or [0]))
            for d in (8192,16384):
                q=[x for x in raw if x['depth']==d and x['stage']!='audit']
                assert len(q)==4 and all(x['limit']==x['usage']['completion_tokens'] for x in q)
                for x in q:
                    a1=next(v for v in raw if v['stage']=='audit' and v['name']==x['name'] and v['depth']==d)
                    assert (a1['prompt_digest'],a1['text'])==(x['prompt_digest'],x['text'])
                y[str(d)]=metrics(q)
                y[str(d)]['server_mib']=server_memory(procs,windows[:4] if d==8192 else windows[7:11])
                y[str(d)]['answer']=next(x['text'] for x in raw if x['depth']==d and x['name']=='code')
    if not partial:
        count=sum(len(profiles(k)) for k in KEYS)
        assert len(runs)==len(expected)==count and {c['run'] for c in runs}==expected=={s['run'] for s in sensors}
        assert len(list((path/'raw').glob('*.jsonl')))==count
        assert set(result)==set(KEYS)
    return result
def edge(path):
    source=path/'edge'
    log=(source/'checks/runtime.txt').read_text()
    results={}
    runs=table(source/'driver/conditions.csv')
    sensors=table(source/'driver/sensors.csv')
    pairs=[(k,'p43') for k in KEYS]
    tags={k+'-'+p+'-chat-fine' for k,mode in pairs for p in ('stock',mode)}
    assert len(runs)==len(tags) and {x['run'] for x in runs}==tags=={x['run'] for x in sensors}
    assert all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in sensors)
    for k,mode in pairs:
        offsets=wide
        d=read(source/'checks'/(k+'.json'))
        m=read(path/'reference/checks'/(k+'.json'))['meta'][0]
        assert d==read(path/'reference/edits'/(k+'.json'))
        assert d['identical'] and re.fullmatch('[a-f0-9]{64}',d['sha256'])
        a,b=[f'{k}-{p}-chat-fine' for p in ('stock',mode)]
        req=rows(source/'checks'/(a+'.requests'))
        assert req==rows(path/'reference/edits'/(a+'.requests'))
        assert req==rows(source/'checks'/(b+'.requests')) and len(req)==17+2*len(offsets)
        assert all(0<x['generated']<=x['limit'] for x in req)
        assert sum(x['generated'] for x in req)*m['vocab']==d['scores']
        # Some GGUFs emit EOS early. Require each generated ID and compare the
        # full logit vector even for EOS, using the stock request as the length.
        assert [x['limit'] for x in req]==[16]+2*([1]*8+[4]*len(offsets))
        assert all(x['generated']==len(x['tokens']) for x in req)
        for r,h in zip(req,d['checks'],strict=True):
            assert h['depth']==r['depth'] and h['input']==r['digest'] and h['scores']==r['generated']*m['vocab']
            assert re.fullmatch('[a-f0-9]{64}',h['sha256'])
        x,y=[rows(source/'raw'/(tag+'.jsonl')) for tag in (a,b)]
        assert [(r['depth'],r['offset']) for r in y]==[(depth,i) for depth in (8192,16384) for i in offsets]
        used=set()
        part=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+b+'\n',1)[1],flags=re.M)[0]
        f=dispatch(part)
        assert not any(w in part for w in ('P31 rejected','P40 rejected','P40 bypass','P31 restore mismatch','attention mismatch','P29 mismatch'))
        for tag in (a,b):
            section=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
            assert re.findall(r'P20 vocab=(\d+)',section)==[str(m['vocab'])]
            assert f"offloaded {m['layers']}/{m['layers']} layers to GPU" in section
        edits=[i for i in req if i['limit']==4]
        for l,r,row in zip(x,y,edits,strict=True):
            assert all(l[n]==r[n] for n in ('depth','offset','index','old','new','tokens','text'))
            assert r['index']==r['depth']-128+r['offset'] and r['old']!=r['new']
            assert r['cache']+r['fresh']==r['depth'] and r['cache']<=r['index']
            assert all(r[t]==row[t] for t in ('depth','tokens','text'))
        matrix=backbone(part,k,mode,True)
        assert planes(part,mode,True) is None
        tested,=re.findall(r'P41 direct=([0-9]+) checked=([0-9]+) floats=([0-9]+) copies=0',part)
        assert all(int(x)>0 for x in tested)
        matrix['four']=list(map(int,tested))
        assert 'P41 saved=50 restored=0 bypass=0 bytes=105664512' in part
        assert re.search(r'P41 mmq=[1-9][0-9]* verified=[1-9][0-9]*',part)
        projection=head(part,k,mode,True)
        assert not f['q6'] and not f['copies']
        loads=reads=0
        if k=='q4':
            for r,plan in zip(y,f['plans'],strict=True):
                start,shared,skip,gpu,refresh=plan
                assert r['index']==r['depth']-128+r['offset']==start+shared and r['old']!=r['new']
                assert r['cache']+r['fresh']==r['depth'] and r['cache']==start+skip<=r['index']
                used.add(skip)
            assert used=={0,16,32,48,56,64,72,75,80,88},(k,used)
            loads,reads,checked=map(int,re.search(r'P31 loads=(\d+) writes=\d+ reads=(\d+) checked=(\d+)',part).groups())
            assert loads==checked==sum(z[2]>0 for z in f['plans'])>0
            assert reads==sum(z[3] for z in f['plans'])
            attn=re.findall(r'P(?:3[289]|42) depth=(\d+) launches=(\d+) captures=(\d+) verified=(\d+) misses=0 splits=(\d+)',part)
            assert len(attn)==2 and all(int(t)-int(c)==int(v)>0 for _,t,c,v,_ in attn)
        results[k]=dict(head=projection,scores=d['scores'],loads=loads,reads=reads,verified=sum(int(t[3]) for t in attn),
            edits=len(x),matrix=matrix)
    return results

def branches(path):
    source=path/'branches'
    a,b=['q4-'+p+'-chat-branches' for p in ('stock','p43')]
    runs=table(source/'driver/conditions.csv')
    sensors=table(source/'driver/sensors.csv')
    assert len(runs)==2 and {x['run'] for x in runs}=={a,b}=={x['run'] for x in sensors}
    assert all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in sensors)
    req=rows(source/'checks'/(a+'.requests'))
    assert req==rows(source/'checks'/(b+'.requests'))
    d=read(source/'checks/q4.json')
    m=read(path/'reference/checks/q4.json')['meta'][0]
    assert d['identical'] and re.fullmatch('[a-f0-9]{64}',d['sha256'])
    assert [r['limit'] for r in req]==[16]+2*([1]*8+[4]*len(cases))
    for r,h in zip(req,d['checks'],strict=True):
        assert r['depth']==h['depth'] and r['digest']==h['input']
        assert 0<r['generated']==len(r['tokens'])<=r['limit']
        assert r['generated']*m['vocab']==h['scores'] and re.fullmatch('[a-f0-9]{64}',h['sha256'])
    assert sum(h['scores'] for h in d['checks'])==d['scores']
    log=(source/'checks/runtime.txt').read_text().split('\n'+b+'\n')[1]
    x,y=[rows(source/'raw'/(tag+'.jsonl')) for tag in (a,b)]
    edits=[r for r in req if r['limit']==4]
    assert [(r['depth'],r['case']) for r in y]==[(depth,i) for depth in (8192,16384) for i in range(len(cases))]
    for l,r,t in zip(x,y,edits,strict=True):
        assert all(r[k]==l[k] for k in ('depth','case','prefix','tokens','text'))
        assert all(r[k]==t[k] for k in ('depth','tokens','text'))
        assert r['fresh']+r['cache']==r['depth']
        assert (r['fresh']==4)==(r['case'] in (2,5,7,10,11,12,13,14))
    for depth in (8192,16384):
        q=[r for r in y if r['depth']==depth]
        inputs=[r['digest'] for r in edits if r['depth']==depth]
        for i,j in ((0,2),(3,5),(5,7)):
            assert q[i]['prefix']==q[j]['prefix'] and inputs[i]!=inputs[j]
        for i,j in ((8,10),(9,11)):assert inputs[i]==inputs[j]
        for i,j in ((8,12),(9,13),(12,14)):assert inputs[i]!=inputs[j] and q[i]['prefix']==q[j]['prefix']
        assert re.findall(r'P41 (store|reuse) pos='+str(depth-4),log)==['store']*10+['reuse']*2+['store']*3
        assert q[6]['prefix']!=q[5]['prefix'] and inputs[1]==inputs[4]
        assert log.count(f'P40 restore prefix={depth-4} checked=1')==8
        assert log.count(f'P40 reused end={depth-4}')==8
    assert 'P40 bypass' not in log and 'P40 rejected' not in log and 'mismatch' not in log
    return dict(scores=d['scores'],hits=16,exact=4,edits=len(x))

def first(path):
    source=path/'first'
    tag='q4-p43-chat-wide-firstscore-clean'
    run,=table(source/'driver/conditions.csv')
    sensors=table(source/'driver/sensors.csv')
    assert run['run']==tag and sensors and all(r['run']==tag and 0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in sensors)
    raw=rows(source/'raw'/(tag+'.jsonl'))
    stock=rows(path/'raw/q4-stock-chat-wide-clean.jsonl')
    assert rows(source/'checks'/(tag+'.requests'))==rows(path/'checks/q4-stock-chat-wide-clean.requests')
    log=(source/'checks/runtime.txt').read_text()
    check41(log,'p43')
    assert [r[2] for r in dispatch(log)['plans']]==[75,75,124,124,124,124,73]*2
    checks=read(source/'checks'/(tag+'.scores.json'))
    ref=read(path/'reference/checks/q4.json')['checks']
    assert len(raw)==14 and len(checks)==10
    for x,y in zip(raw,stock,strict=True):
        assert all(x[k]==y[k] for k in ('depth','stage','name','prompt_digest','limit','text','stop'))
        assert x['timings']['prompt_n']==(53 if x['stage']=='first' else 55 if x['name']=='code' else 4)
    for x,h in zip((x for x in raw if x['stage']!='second'),checks,strict=True):
        assert h in ref and (h['depth'],h['name'],h['tokens'])==(x['depth'],x['name'],x['usage']['completion_tokens'])
    return sum(h['scores'] for h in checks)

def all_checks(path=root):
    from profile43 import modules
    libs=modules('q4','p43')
    assert 'joint43' not in libs and 'split43' not in libs and libs.count('output43')==1
    assert [x for x in libs if x!='output43']==modules('q4','p41')
    batches=[path,path/'repeat2',path/'repeat3']
    runs=[check(q)['q4'] for q in batches]
    aggregate={}
    for p in profiles('q4'):
        tag=f'q4-{p}-chat-wide-clean'
        raw=[r for q in batches for r in rows(q/'raw'/(tag+'.jsonl')) if r['stage']!='audit']
        aggregate[p]={str(d):metrics([r for r in raw if r['depth']==d]) for d in (8192,16384)}
    smoke=path/'smoke/checks'
    stock=read(smoke/'api-q4-stock.json')
    assert stock['unauthenticated']==401 and stock['stream_equal'] and stock['checks']
    for p in ('p43','p41','p42'):assert read(smoke/f'api-q4-{p}.json')==stock
    return dict(joint=replay(path,'joint'),split=replay(path,'split'),kernels=kernels(path),long=lengthy(path),runs=runs,aggregate=aggregate,edge=edge(path)['q4'],branches=branches(path),first_scores=first(path))

if __name__=='__main__':
    data=all_checks()
    for profile,result in data['aggregate'].items():
        print(profile,*[f"{k} {v['decode']:.2f} t/s, {v['hits60']}/12" for k,v in result.items()])
    print(data['edge'],data['branches'])
