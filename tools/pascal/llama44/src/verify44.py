from pathlib import Path
import csv,hashlib,math,json,os,re,statistics as st,sys
from selection37 import SHAPES
from profile44 import KEYS,profiles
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
    label={'p44':'P44','p43':'P43','p41':'P37'}.get(p)
    assert re.findall(r'(P\d+) variant=',part)==([label] if label else [])
    if not label:return None
    rec=re.findall(label+r' variant=(\w+) calls=(\d+) bytes=(\d+) tests=(\d+) floats=(\d+)',part)
    row,=rec
    data=dict(zip(('calls','bytes','tests','floats'),map(int,row[1:]),strict=True))
    data['variant']=row[0]
    _,rows=SHAPES[k]
    assert data['calls']>0 and data['bytes']==(521472000 if p=='p43' else 0)
    assert row[0]==('430' if p=='p44' else '431' if p=='p43' else '2811') and data['floats']==rows*data['tests']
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
    assert vals and all(0 < x <= 8192 for x in vals)
    return max(vals)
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


def decode(q):
    for x in q:
        t=x['timings']
        assert t['predicted_n']>1 and 0<t['predicted_ms']<1000*x['wall']
        assert math.isclose(t['predicted_per_second'],1000*(t['predicted_n']-1)/t['predicted_ms'],rel_tol=1e-6)
    return 1000*sum(x['timings']['predicted_n']-1 for x in q)/sum(x['timings']['predicted_ms'] for x in q)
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
            f['phase41']=check41(part,p); assert 'P42 ' not in part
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
DEPTHS=(8192,16384)
def telemetry(folder,tags):
    c=table(folder/'driver/conditions.csv')
    data=table(folder/'driver/sensors.csv')
    assert [r['run'] for r in c]==tags and {r['run'] for r in data}==set(tags)
    for r in c:
        assert r['mode_before']==r['mode_used']==r['mode_after'] and r['backend']=='cuda'
        samples=[x for x in data if x['run']==r['run']]
        assert all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in samples)
        ts=[float(x['s']) for x in samples]
        assert 0<=ts[0]<1 and all(0<b-a<=2 for a,b in zip(ts,ts[1:]))
        assert 0<=float(r['wall_s'])-ts[-1]<3
        assert all(int(r[k])>=0 for k in ('cap_us','thermal_us','brake_us'))
    return (folder/'checks/runtime.txt').read_text()
def trace(path):
    folder=path/'trace'
    log=telemetry(folder,['locate44'])
    assert 'offloaded 33/33 layers to GPU' in log
    stats=[tuple(map(int,x)) for x in re.findall(
        r'P44 trace d=(\d+) m=(\d+) c=(\d+) first=(-?\d+) diff=(\d+) top=(\d+) rope=(\d+)',log)]
    assert [x[:3] for x in stats]==[(d,m,c) for d in DEPTHS for m in (1,2,3) for c in (2,4)]
    raw=table(folder/'layers.csv')
    assert len(raw)==552*len(stats)
    template=[(r['key'],r['words']) for r in raw[:552]]
    assert len(set(k for k,w in template))==552
    assert {int(k.split('/')[0]) for k,w in template}==set(range(32))
    assert sum(int(w) for k,w in template)==89401344
    groups={}
    for i,(d,m,c,first,diff,top,rope) in enumerate(stats):
        batch=raw[i*552:(i+1)*552]
        assert [(r['key'],r['words']) for r in batch]==template
        for n,r in enumerate(batch):
            assert tuple(int(r[k]) for k in ('depth','mode','cols','order'))==(d,m,c,n)
            t,j,b,w=(int(r[k]) for k in ('first','index','changed','words'))
            assert w>0 and w%48==0 and 0<=b<=w
            assert all(re.fullmatch('[a-f0-9]{8}',r[k]) for k in ('expected','actual'))
            if b:assert 0<=t<48 and 0<=j<w//48 and r['actual']!=r['expected']
            else:assert j==t==-1 and r['actual']==r['expected']=='00000000'
        bad=[r for r in batch if int(r['changed'])]
        if m==3:
            assert not bad and (first,diff,top,rope)==(-1,0,0,16*48//c)
        else:
            assert 0<diff<=48*248320 and 0<=top<=48 and 0<=first<48 and rope==0
            assert bad[0]['key']==('3/Q' if m==2 else '0/attn_qkv.weight.out') and bad[0]['first']=='0'
        groups[d,m,c]=(bad,first,diff,top)
    return groups
def joint(path):
    folder=path/'joint'
    log=telemetry(folder,['replay44'])
    assert 'offloaded 33/33 layers to GPU' in log
    data=table(folder/'joint.csv')
    assert [(int(r['depth']),int(r['cols'])) for r in data]==[(d,c) for d in DEPTHS for c in (1,2,4)]
    for r in data:
        assert int(r['tokens'])==48 and 0<float(r['ms'])<60000
        assert int(r['different'])==int(r['topdiff'])==float(r['max_abs'])==0
        assert r['state_equal']=='1' and int(r['state_bytes'])>0
        hits=[int(r[k]) for k in ('q4_calls','q6_calls','other_calls','rope_calls')]
        calls=0 if r['cols']=='1' else 48//int(r['cols'])
        assert hits==[calls*n for n in (172,1,76,16)]
    for d in DEPTHS:
        sizes={int(r['state_bytes']) for r in data if int(r['depth'])==d}
        assert len(sizes)==1 and min(sizes)>=d*32768
    assert int(data[-1]['state_bytes'])>int(data[0]['state_bytes'])
    return data
def all_checks(path=root):
    from profile44 import modules
    assert profiles('q4')==('stock','p41','p43','p44') and not modules('q4','stock')
    libs=modules('q4','p44')
    assert not set(libs).intersection(('joint43','trace44','rope44','split43','output43'))
    assert libs.count('output44')==1 and [x for x in libs if x!='output44']==modules('q4','p41')
    for label in ('before','after'):
        probe=(path/'driver'/(label+'.txt')).read_text()
        assert 'NVIDIA GeForce GTX 1070,' in probe
        params=re.findall(r"Attribute '(GPUPowerMizerMode|GPUMemoryTransferRateOffsetAllPerformanceLevels|GPUGraphicsClockOffsetAllPerformanceLevels)' .*?: (-?\d+)\.",probe)
        assert len(params)==3
        fields=probe.splitlines()[1].split(', ')
        settings=(fields[:3],fields[4:7],params)
        if label=='before':initial=settings
        else:assert settings==initial
    runs=check(path)['q4']
    telemetry(path,['q4-'+p+'-chat-wide-clean' for p in ('stock','p41','p44','p43')])
    smoke=path/'smoke'
    telemetry(smoke,['api-q4-stock','api-q4-p44'])
    stock=read(smoke/'checks/api-q4-stock.json')
    assert stock['unauthenticated']==401 and stock['stream_equal'] is True and len(stock['checks'])==5
    assert stock['model']=='q4' and stock['chat']==stock['cold']['text']
    assert stock['cold']['cached']==0 and stock['warm']['cached']>0
    assert stock['completion'] and all(row['text'] and row['usage']>0 for row in stock['checks'])
    assert stock==read(smoke/'checks/api-q4-p44.json')
    if (path/'eindcontrole').exists():
        extra=path/'eindcontrole'
        telemetry(extra,['api-q4-stock','api-q4-p44'])
        for profile in ('stock','p44'):
            assert stock==read(extra/'checks'/f'api-q4-{profile}.json')
    return runs,trace(path),joint(path)
if __name__=='__main__':
    all_checks()
    print('OK — API, referentie, 32 lagen, logits en eindtoestand')
