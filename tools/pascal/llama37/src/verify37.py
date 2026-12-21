"""Recompute the Q6_K output API and exact-score comparison without requiring CUDA."""
from pathlib import Path
import csv,hashlib,math,json,os,re,statistics as st,sys
from selection37 import options,code,choose,SHAPES
from profile37 import KEYS,PREV,prior,profiles
from inventory36 import expected as matrix_usage
from profile34 import OTHER
from fine31 import offsets as wide,transfer_offsets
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
    return dict(api=speed(q),short=speed(q[::2]),medium=speed(q[1::2]),first=speed(q[:2]),repeat=speed(q[2:]),
        rates=rates,hits=sum(v>=50 for v in rates),ttft=st.median(tt),fresh=[x['timings']['prompt_n'] for x in q],
        prompt_ms=st.mean(x['timings']['prompt_ms'] for x in q),
        decode=1000*sum(x['timings']['predicted_n']-1 for x in q)/sum(x['timings']['predicted_ms'] for x in q))
def dispatch(part):
    def capture(p):return [list(map(int,x)) for x in re.findall(p,part)]
    def total(p):return sum(map(int,re.findall(p,part)))
    matrices=capture(r'P20 calls q4=(\d+) q6=(\d+) q8=(\d+) copies=(\d+) bytes=(\d+) skips=(\d+)')
    assert len(matrices)<=1
    q4,q6,q8,copies,packed,skip=matrices[0] if matrices else [0]*6
    assert 0<=skip<=copies and (not copies or packed>0)
    plans=capture(r'P31 base=(\d+) shared=(\d+) skip=(\d+) gpu=(\d+) refresh=(\d+)')
    return dict(q4=q4,q6=q6,q8=q8,copies=copies,packed=packed,skips=skip,plans=plans,
        attn=total(r'P32 depth=\d+ launches=(\d+)'),replays=total(r'P20 graphs target=\d+ captures=\d+ replays=(\d+)'),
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
    rec=re.findall(r'P37 variant=(\w+) calls=(\d+) bytes=(\d+) tests=(\d+) floats=(\d+)',part)
    if p not in ('p37','lean37','pack37'):
        assert not rec
        return None
    row,=rec
    data=dict(zip(('calls','bytes','tests','floats'),map(int,row[1:]),strict=True))
    data['variant']=row[0]
    width,rows=SHAPES[k]
    assert data['calls']>0 and data['bytes']==(width//256*rows*210 if p=='pack37' else 0)
    assert (row[0]=='packed')==(p=='pack37') and data['floats']==rows*data['tests']
    if trace:assert 0<data['tests']<=3
    else:assert data['tests']==0
    return data
def backbone(part,k,p,trace=False):
    rec=re.findall(r'P36 tensors=(\d+) bytes=(\d+) skips=(\d+) q4=(\d+) q5=(\d+) tests1=(\d+) floats=(\d+) direct=(\d+)',part)
    if k not in PREV or p=='stock':
        assert not rec
        return None
    row,=rec
    data=dict(zip(('tensors','bytes','skips','q4','q5','tests1','floats','direct'),map(int,row),strict=True))
    assert data['tensors']>0 and data['skips']==0 and data['direct']>0
    assert (data['q4']>0)==(k not in ('k5','q25')) and (data['q5']>0)==(k not in OTHER)
    if trace:assert data['tests1']==data['tensors'] and data['floats']>0
    else:assert data['tests1']==data['floats']==0
    return data
def server_memory(procs,windows):
    vals=[int(r['fb_MiB']) for r in procs if r['group']=='server' and r['fb_MiB']!='-'
          and any(a<=int(r['time_ns'])<=b for a,b in windows)]
    return max(vals,default=None)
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
            if p!='stock' and k!='q7':
                assert f['replays']>0,(tag,f)
                if k in ('q4','k4','k5','q25','q9'):assert f['plans'] and f['attn']>0 and f['gdn']>0,(tag,f)
                if k in OTHER:assert f['words']>0
            if p in ('p36','p34') and k!='q08':
                assert f['q6']>0 and f['copies']>0 and f['skips']==0
                w,n=SHAPES[k]
                if k!='q4':assert f['packed']==w//256*n*210
            if p in ('p37','lean37'):
                assert not f['q6']
                if k!='q4' or p=='lean37':assert f['copies']==0
                else:assert f['q4']>0 and f['skips']==0
            f['kquant']=backbone(part,k,p)
            f['head']=head(part,k,p)
            if f['plans']:
                assert len(f['plans'])==14
                for r,(start,shared,skip,gpu,refresh) in zip(raw,f['plans'],strict=True):
                    assert start==r['depth']-128 and 0<=skip<=shared and start+skip==r['timings']['cache_n']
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
    pairs=[(k,'p37') for k in KEYS]+[('q4','lean37'),('q7','pack37')]
    tags={k+'-'+p+'-chat-fine' for k,mode in pairs for p in ('stock',mode)}
    assert len(runs)==len(tags) and {x['run'] for x in runs}==tags=={x['run'] for x in sensors}
    assert all(0<int(x['temp_C'])<81 and int(x['free_MiB'])>=140 for x in sensors)
    for k,mode in pairs:
        offsets=transfer_offsets if k in OTHER else wide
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
        assert not any(w in part for w in ('P31 rejected','P31 restore mismatch','attention mismatch','P29 mismatch'))
        for tag in (a,b):
            section=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
            assert re.findall(r'P20 vocab=(\d+)',section)==[str(m['vocab'])]
            assert f"offloaded {m['layers']}/{m['layers']} layers to GPU" in section
        floats=sum(map(int,re.findall(r'P29 packed=\d+ four=\d+ checked=\d+ floats=(\d+)',part)))
        edits=[i for i in req if i['limit']==4]
        for l,r,row in zip(x,y,edits,strict=True):
            assert all(l[n]==r[n] for n in ('depth','offset','index','old','new','tokens','text'))
            assert r['index']==r['depth']-128+r['offset'] and r['old']!=r['new']
            assert r['cache']+r['fresh']==r['depth'] and r['cache']<=r['index']
            assert all(r[t]==row[t] for t in ('depth','tokens','text'))
        matrix=backbone(part,k,mode,True)
        projection=head(part,k,mode,True)
        assert not f['q6']
        loads=reads=0
        attn=[]
        if k in ('q4','k4','k5','q25','q9'):
            for r,plan in zip(y,f['plans'],strict=True):
                start,shared,skip,gpu,refresh=plan
                assert r['index']==r['depth']-128+r['offset']==start+shared and r['old']!=r['new']
                assert r['cache']+r['fresh']==r['depth'] and r['cache']==start+skip<=r['index']
                used.add(skip)
            assert used==({0,72} if k=='q25' else {0,16,32,48,56,64,72,80,88}),(k,used)
            loads,reads,checked=map(int,re.search(r'P31 loads=(\d+) writes=\d+ reads=(\d+) checked=(\d+)',part).groups())
            assert loads==checked==sum(z[2]>0 for z in f['plans'])>0
            assert reads==sum(z[3] for z in f['plans'])
            attn=re.findall(r'P32 depth=(\d+) launches=(\d+) captures=(\d+) verified=(\d+) misses=0 splits=(\d+)',part)
            assert len(attn)==2 and all(int(t)-int(c)==int(v)>0 for _,t,c,v,_ in attn)
        results[k if mode=='p37' else mode]=dict(head=projection,scores=d['scores'],loads=loads,reads=reads,verified=sum(int(t[3]) for t in attn),
            edits=len(x),head_floats=floats,kquant=matrix)
    return results
def all_checks(path=root):
    batches=[path,path/'repeat2']
    runs=[check(q) for q in batches]
    aggregate={}
    speed=options(path/'micro/micro.csv')
    plan=read(path/'src/selection37.json')
    assert set(plan)==set(speed) and code(plan)==(path/'src/dispatch37.cuh').read_text()
    if (path/'SHA256SUMS').exists():assert choose(speed)==plan
    edges=edge(path)
    inventory=read(path/'src/inventory36.json')
    prior_plan=read(path/'src/selection36.json')
    for k in KEYS:
        selected=plan[' '.join(map(str,SHAPES[k]))]
        assert edges[k]['head']['variant']==selected
        if k in PREV:
            for field,n in matrix_usage(inventory[k],prior_plan,'p36').items():
                assert edges[k]['kquant'][field]==n
        for r in runs:
            a,b=r[k]['p37']['dispatch'],r[k][prior(k)]['dispatch']
            assert a['head']['variant']==selected
            if k in PREV:
                for field in ('tensors','direct','bytes'):
                    assert a['kquant'][field]==b['kquant'][field]==edges[k]['kquant'][field]
            if k=='q4':
                w,n=SHAPES[k]
                assert b['packed']-a['packed']==w//256*n*210
                assert r[k]['lean37']['dispatch']['head']['variant']==selected==edges['lean37']['head']['variant']
        agg=aggregate[k]={}
        for p in profiles(k):
            tag=k+'-'+p+'-chat-wide-clean'
            timed=[z for q in batches for z in rows(q/'raw'/(tag+'.jsonl')) if z['stage']!='audit']
            combined=agg[p]={}
            for d in (8192,16384):
                req=[z for z in timed if z['depth']==d]
                assert len(req)==8
                m=metrics(req)
                del m['first'],m['repeat']
                m['by_run']=[run[k][p][str(d)]['api'] for run in runs]
                combined[str(d)]=m
        for mode in (('p37','lean37') if k=='q4' else ('p37',)):
            a,b=[read(path/'smoke/checks'/('api-'+k+'-'+p+'.json')) for p in ('stock',mode)]
            assert a==b and a['model']==k and a['unauthenticated']==401 and a['stream_equal']
            assert a['cold']['cached']==0 and a['cold']['text']==a['chat']
            assert a['warm']['fresh']+a['warm']['cached']==a['cold']['fresh']>0
            assert a['warm']['text'] and a['warm']['tokens']>0 and a['cold']['tokens']>0
            assert a['chat'] and a['completion'] and len(a['checks'])==5
            assert all(x['text'] and x['usage']>0 for x in a['checks'])
    return dict(models=aggregate,runs=runs,edges=edges,kernel=speed)
if __name__=='__main__':
    if '--partial' in sys.argv:
        for q in [root,root/'repeat2']:
            if (q/'checks/runtime.txt').exists():print(q.name,sum(len(z) for z in check(q,True).values()),'verified')
    else:
        z=all_checks()
        (root/'summary.json').write_text(json.dumps(z,indent=2)+'\n')
        print('56 API runs, 11 edit comparisons, 10 launcher comparisons, 7 kernel shapes verified')
