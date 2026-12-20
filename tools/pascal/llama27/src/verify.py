"""Recompute rates and require agreement with both the baseline texts and the audited logits."""
if not __debug__:raise SystemExit('Run Python without optimization')
from pathlib import Path
import os,json,re,csv,hashlib,sys,math,statistics as st
o=Path(os.environ['O'])
def read(p):return json.loads((o/p).read_text())
from functools import lru_cache
@lru_cache(maxsize=None)
def lines(p):return list(map(json.loads,(o/p).read_text().splitlines()))
def sha(p):return hashlib.sha256((o/p).read_bytes()).hexdigest()
raw=o/'raw'
sensors=list(csv.DictReader((o/'driver/sensors.csv').open()))
conditions={r['run']:r for r in csv.DictReader((o/'driver/conditions.csv').open())}
runtime=(o/'checks/runtime.txt').read_text()
def latency(q):
    t=[r['deltas'][0]*1000 for r in q]
    return dict(first_ms=t,median_ms=st.median(t),mean_ms=st.mean(t),min_ms=min(t),max_ms=max(t))
def rates(q):
    n=sum(x['timings']['predicted_n'] for x in q)
    ms=sum(x['timings']['predicted_ms'] for x in q)
    sec=sum(x['wall'] for x in q)
    prompt=sum(x['timings']['prompt_ms'] for x in q)
    assert all(0<r['timings']['predicted_ms']<r['wall']*1000 and r['timings']['prompt_ms']>0 for r in q)
    gen=[(r['timings']['predicted_n']-1)*1000/r['timings']['predicted_ms'] for r in q]
    wall=[r['timings']['predicted_n']/r['wall'] for r in q]
    return dict(**(latency(q) if q[0]['deltas'] else {}),tokens=n,requests=len(q),tps=(n-len(q))*1000/ms,http_tps=n/sec,
        rates=gen,http_rates=wall,http_above50=sum(r>=50 for r in wall),above50=sum(r>=50 for r in gen),
        prompt_ms=prompt/len(q),other_ms=(sec*1000-prompt-ms)/len(q),wall_ms=1000*sec/len(q),
        input_tokens=[r['timings']['prompt_n'] for r in q],predicted_ms=ms/len(q))
def verify_trace(tag,model):
    trace=read(f'checks/{tag}.trace.json')
    base=model+'-stock'+('-chat' if '-chat' in tag else '')
    ref=read(f'checks/{base}.trace.json')
    req=lines(f'checks/{tag}.requests')
    assert trace['tag']==tag and trace['finite'] and trace['identical']
    assert trace['vocab']=={'q4':248320,'q9':248320}[model]
    assert 992==trace['rows']==trace['equal_rows']==sum(x['generated'] for x in req)
    assert trace['scores']==trace['rows']*trace['vocab']
    assert re.fullmatch('[a-f0-9]{64}',trace['sha256']) and trace['sha256']==ref['sha256']
    assert trace['requests']==ref['requests']
    for prev in ('phase22','phase23','phase24','phase25','phase26'):
        old=read('reference/'+prev+'.trace.json')
        assert trace['sha256']==old['sha256'] and trace['requests']==old['requests']
    for i,(r,h) in enumerate(zip(req,trace['requests'],strict=True)):
        assert h['index']==i and h['rows']==h['equal_rows']==r['generated']
        if r['tokens'] is None:assert '-chat' in tag and r['limit'] in (32,64,128)
        else:assert r['generated']==len(r['tokens'])
        assert h['max_abs']==0 and h['first_difference'] is None and h['prompt']==r['digest'] and h['depth']==r['depth']
    return {k:v for k,v in trace.items() if k!='requests'}
def attach(tag,model,req,d):
    samples=[r for r in sensors if r['run']==tag]
    cond=conditions[tag]
    assert cond['mode_before']==cond['mode_used']==cond['mode_after']
    d.update(temp=max(int(r['temp_C']) for r in samples),free=min(int(r['free_MiB']) for r in samples),
             thermal_us=int(cond['thermal_us']),wall_s=float(cond['wall_s']),requests=len(req),responses_sha256=sha(f'checks/{tag}.requests'))
    assert d['temp']<81 and d['free']>=140
    log=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+runtime).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
    offload=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',log)
    assert offload==[('33','33')]
    d['gpu_layers']=int(offload[0][0])
    assert re.search(r'flash_attn\s*=\s*enabled',log)
    opt='-stock' not in tag
    hooks=re.findall(r'P20 calls q4=(\d+) q6=(\d+) q8=(\d+) copies=(\d+) bytes=(\d+) skips=(\d+)',log)
    assert bool(hooks)==(opt and model=='q4')
    if hooks:
        assert len(hooks)==1
        q4,q6,q8,copies,nbytes,skips=map(int,hooks[0])
        assert q4>0 and q6>0 and q8==0 and copies==173
        d['cuda']=dict(q4=q4,q6=q6,copies=copies,bytes=nbytes,skips=skips)
        if opt:
            extra=re.findall(r'P21 extra copies=(\d+) q5=(\d+) q41=(\d+)',log)
            assert len(extra)==1
            count,a,b=map(int,extra[0])
            assert count==28 and a>0 and b>0
            d['extra']=dict(copies=count,q5=a,q41=b)
    if opt:
        hits=re.findall(r'P22 reused checkpoint=(\d+) tail=(\d+) hits=(\d+)',log)
        depths=[8192,16384] if '-p27-' in tag else [8192]*5+[16384]*5
        assert [tuple(map(int,x)) for x in hits]==[(d-128,128,i+1) for i,d in enumerate(depths)],tag
        bpe=re.findall(r'P22 tokenizer hits=(\d+) misses=(\d+)',log)
        assert len(bpe)==1 and min(map(int,bpe[0]))>0
        d['tokenizer_hits'],d['tokenizer_misses']=map(int,bpe[0])
        d['reuse']=len(hits)
        d['boundary']=int(hits[0][1])
    if opt:
        counts=re.findall(r'P23 checkpoint allocations=(\d+) pinned=(\d+) recycled=(\d+)',log)
        assert len(counts)==1
        alloc,pinned,recycled=map(int,counts[0])
        assert 0<alloc<=4 and pinned<=alloc and recycled>=10
        d['storage']=dict(created=alloc,pinned=pinned,reused=recycled)
        text=re.findall(r'P23 text hits=(\d+) misses=(\d+)',log)
        assert len(text)==1 and min(map(int,text[0]))>0
        d['prefix_hits'],d['prefix_misses']=map(int,text[0])
        if opt:
            init=[tuple(map(int,x)) for x in re.findall(r'P23 sampler total=(\d+) start=(\d+)',log)]
            for depth in (8192,16384):assert init.count((depth,depth-64))>=5,(tag,init)
            d['sampler']=len(init)
        ffn=re.findall(r'P23 FFN matched32=(\d+) matched64=(\d+) misses=(\d+) skipped=(\d+)',log)
        if '-cache' not in tag:assert not ffn
        else:
            assert len(ffn)==1
            a,b,m,z=map(int,ffn[0])
            assert a+b>0 and m>0
            d['matrices']=dict(matched32=a,matched64=b,miss=m,skip=z)
    if '-p26-' in tag:
        checkpoints=[tuple(map(int,x)) for x in re.findall(r'P24 checkpoint=(\d+) generation=(\d+) common=(\d+)',log)]
        assert checkpoints==[(d-128,g,n) for g,d in enumerate((8192,16384),1) for n in (0,33,33,56,64)],checkpoints
        hits=re.findall(r'P24 attention h64=(\d+) h32=(\d+) misses=(\d+) fallback=(\d+)',log)
        assert len(hits)==1
        b,a,m,z=map(int,hits[0])
        assert (a,b,m,z)==(48,16,16,0),(tag,hits)
        d['attention']=dict(matched32=a,matched64=b,miss=m,skip=z,columns=32*a+64*b,total=124*8*10)
    else:
        assert 'P24 attention' not in log
    if opt:
        short=re.findall(r'P20 shortlist fast=(\d+) full=(\d+)',log)
        assert short
        d['shortlist']=dict(fast=sum(int(x) for x,y in short),full=sum(int(y) for x,y in short))
    if opt:
        graph=re.findall(r'P20 graphs target=(\d+) captures=(\d+) replays=(\d+)',log)
        assert graph
        d['graphs']=dict(captures=sum(int(y) for x,y,z in graph),replays=sum(int(z) for x,y,z in graph))
    if 'graphs' in d:
        assert d['graphs']['captures']>0 and d['graphs']['replays']>0
    if 'shortlist' in d:
        assert sum(d['shortlist'].values())==sum(x['generated'] for x in req)
    if tag.endswith('-clean'):assert 'P20 vocab=' not in log
    else:d['trace']=verify_trace(tag,model)
    if opt:
        d.update(recurrent(tag,log))
        g=d['gdn']
        assert g['other']==g['direct']==0
        if '-device' not in tag:
            h=d['mirror']
            assert h['saved']+h['skips']==2 and h['bytes']==(52691548 if h['saved'] else 0)
        if '-p26-' in tag:
            assert h['hits']==8 and h['saved']==2 and g['split']==3360
        else:
            assert ('-device' in tag or h['hits']==0) and g['split']==3600,(tag,g)
            d['side']=points(log,False,'-device' in tag)
        d['fusion']=fusion(tag,log)
    return d

def points(log,boundary,device):
    plans=[tuple(map(int,x)) for x in re.findall(r'P27 base=(\d+) shared=(\d+) skip=(\d+)',log)]
    saved=[tuple(map(int,x)) for x in re.findall(r'P27 saved=(\d+) base=(\d+) pinned=(\d+)',log)]
    attention=re.findall(r'P27 attention hits=(\d+) misses=(\d+)',log)
    skips=[0,0,32,32,64,64,64,0,32] if boundary else [0,32,32,32,64]
    assert [(b,n) for b,c,n in plans]==[(b,n) for b in (8064,16256) for n in skips],plans
    assert all(c>=n and n in (0,32,64) for b,c,n in plans)
    shared=[0,31,32,63,64,96,123,64,32] if boundary else [53,33,33,56,66]
    assert [c for b,c,n in plans]==shared*2,plans
    exp=[(n,b) for b,c,z in plans for n in (32,64) if n>z]
    assert [(n,b) for n,b,p in saved]==exp,saved
    assert all(p or (device and n==64) for n,b,p in saved)
    gpu=re.findall(r'P27 device writes=(\d+) reads=(\d+) header=(\d+)',log)
    if device:
        assert len(gpu)==1
        writes,reads,size=map(int,gpu[0])
        assert writes==sum(p==0 for n,b,p in saved) and 0<size<1048576
        on_device=False
        positions=iter(saved)
        actual=0
        for b,c,n in plans:
            if n==64:
                actual+=int(on_device)
            else:
                if n==0:next(positions)
                on_device=not next(positions)[2]
        assert actual==reads and writes>0,(reads,actual,writes)
    else:assert not gpu
    assert attention==[(str(8*(len(plans)+len(exp))),'0')],attention
    return dict(plans=plans,saved=saved,device=gpu,tiles=int(attention[0][0]),avoided=sum(z for b,c,z in plans))

def recurrent(tag,log):
    raw=re.findall(r'P25 GDN split=(\d+) direct=(\d+) short=(\d+) other=(\d+)',log)
    assert len(raw)==1,(tag,raw)
    split,direct,short,other=map(int,raw[0])
    assert split+direct>0 and short>0,(tag,raw)
    d=dict(gdn=dict(split=split,direct=direct,short=short,other=other))
    mirror=re.findall(r'P25 mirror saved=(\d+) hits=(\d+) skipped=(\d+) bytes=(\d+)',log)
    if '-device' in tag:assert not mirror
    else:
        assert len(mirror)==1,(tag,mirror)
        saved,hits,skips,size=map(int,mirror[0])
        assert saved+skips>=2 and hits>=0 and size>=0,(tag,mirror)
        d['mirror']=dict(saved=saved,hits=hits,skips=skips,bytes=size)
    return d
def chatrun(tag,model):
    rows=lines(f'raw/{tag}.jsonl')
    base=lines(f'raw/{model}-stock-chat.jsonl')
    req=lines(f'checks/{tag}.requests')
    assert req==lines(f'checks/{model}-stock-chat.requests')==lines('reference/phase22.requests') and len(req)==27
    assert all(x['limit']==x['generated'] for x in req) and req[0]['limit']==16 and [r['depth'] for r in req if r['limit']==1]==list(range(1024,16385,1024))
    events=[e for e in req if e['limit']>16]
    layout=[('nl',128),('verhaal',128),('night',128),('kort',32),('medium',64)]
    assert [(r['depth'],r['name'],r['limit']) for r in rows]==[(d,name,n) for d in (8192,16384) for name,n in layout]
    for r,b,e in zip(rows,base,events,strict=True):
        t=r['timings']
        assert math.isfinite(r['wall']) and r['wall']*1000>=t['prompt_ms']+t['predicted_ms']>0
        assert t['prompt_ms']>0 and t['predicted_ms']>0
        assert abs(t['prompt_per_second']*t['prompt_ms']/1000-t['prompt_n'])<.01
        assert r['tag']==tag and r['text']==b['text']==e['text'] and r['stop']==b['stop']=='length'
        expected={'nl':128,'verhaal':96,'night':96,'kort':96,'medium':64}[r['name']] if '-p27-' in tag else 128
        assert t['prompt_n']==expected and t['cache_n']+t['prompt_n']==r['depth']==r['usage']['prompt_tokens']==e['depth']
        assert t['predicted_n']==r['usage']['completion_tokens']==e['generated']==r['limit']==e['limit']
        assert r['prompt_digest']==b['prompt_digest']==e['digest']
        assert not t.get('draft_n',0) and t['cache_n']>0
        assert abs(t['predicted_per_second']*t['predicted_ms']/1000-(t['predicted_n']-1))<.01
        delta=r['deltas']
        if '-json-' in tag:assert not delta
        else:
            assert 0<len(delta)<=r['limit'] and all(math.isfinite(x) for x in delta)
            assert t['prompt_ms']<=delta[0]*1000 and 0<delta[0]<=delta[-1]<=r['wall']
            assert all(x<=y for x,y in zip(delta,delta[1:]))
        for prev in ('q4-p26-chat-sse-clean','q4-p26-chat-repeat-sse-clean'):
            old=next(x for x in lines(f'reference/{prev}.jsonl') if x['depth']==r['depth'] and x['name']==r['name'])
            assert old['prompt_digest']==r['prompt_digest'] and old['text']==r['text'] and old['limit']==r['limit']
    return attach(tag,model,req,{})

def metrics(rows):
    results={}
    for d in (8192,16384):
        q=[r for r in rows if r['depth']==d]
        out=results[str(d)]={str(n):rates([r for r in q if r['limit']==n]) for n in (32,64,128)}
        if q[0]['deltas']:
            out['all']=latency(q)
            out['short']=latency([r for r in q if r['limit']<=64])
    return results

profiles={k:'q4-'+k+'-chat' for k in ('stock','p26','p27')}
profiles['p27gpu']='q4-p27-chat-device'
def fusion(tag,log):
    counts=re.findall(r'P26 FFN planned=(\d+) fused=(\d+) checked=(\d+) small=(\d+)',log)
    assert len(counts)==1,(tag,counts)
    planned,done,checked,small=map(int,counts[0])
    snapshots=re.findall(r'P26 snapshots=(\d+)',log)
    assert planned==done and 0<small<done and checked==0
    if '-p26-' in tag:
        assert snapshots==['80'] and (done,small)==(1643,837)
        snaps=80
    else:
        assert not snapshots
        snaps=0
        expect=(2015,1457) if tag.endswith('-boundary') else (1333,837)
        assert (done,small)==expect,(tag,counts)
    return dict(planned=planned,done=done,small=small,long=done-small,checked=checked,snapshots=snaps)

def boundaries():
    base='q4-stock-chat-boundary'
    refs=lines('checks/'+base+'.requests')
    results={}
    for tag in (base,'q4-p27-chat-boundary','q4-p27-chat-device-boundary'):
        tr=read('checks/'+tag+'.trace.json')
        req=lines('checks/'+tag+'.requests')
        rows=lines('raw/'+tag+'.jsonl')
        offsets=[0,31,32,63,64,96,123,-256,64,32,124,125,126,127]
        assert req==refs and len(req)==45
        assert [x['limit'] for x in req]==[16]+([1]*8+[4]*14)*2
        assert [x['depth'] for x in req]==[50]+list(range(1024,8193,1024))+[8192]*14+list(range(9216,16385,1024))+[16384]*14
        for x,y in zip(rows,lines('raw/'+base+'.jsonl'),strict=True):
            for key in ('depth','index','offset','old','new','tokens','text'):assert x[key]==y[key]
        assert [(r['depth'],r['offset']) for r in rows]==[(d,z) for d in (8192,16384) for z in offsets]
        for x,r in zip([x for x in req if x['limit']==4],rows,strict=True):
            assert r['depth']==r['cache']+r['fresh']==x['depth']
            assert r['cache']<=r['index']
        expected=[128]*7+[1028,128,128]+[4]*4 if tag==base else [128,128,96,96,64,64,64,1028,128,96,4,4,4,4]
        assert [r['fresh'] for r in rows]==expected*2
        for x,r in zip([x for x in req if x['limit']==4],rows,strict=True):
            assert r['index']==r['depth']-128+r['offset'] and r['old']!=r['new']
            assert r['tokens']==x['tokens'] and r['text']==x['text']
            if r['offset']<0:assert r['cache']<=r['index']
        ref=read('checks/'+base+'.trace.json')
        assert tr['tag']==tag and tr['sha256']==ref['sha256'] and tr['requests']==ref['requests']
        assert tr['identical'] and tr['finite'] and tr['vocab']==248320
        assert tr['rows']==tr['equal_rows']==sum(x['generated'] for x in req)
        assert tr['scores']==tr['rows']*tr['vocab']
        for x,r in zip(req,tr['requests'],strict=True):
            assert x['digest']==r['prompt'] and x['generated']==r['equal_rows']==r['rows']
            assert r['max_abs']==0 and r['first_difference'] is None
        log=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+runtime).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
        results[tag]=dict(scores=tr['scores'],equal_rows=tr['equal_rows'],sha256=tr['sha256'])
        if tag!=base:
            results[tag].update(side=points(log,True,'-device' in tag),fusion=fusion(tag,log))
    return results

def analyse():
    partial='--partial' in sys.argv
    def exists(tag):return (raw/(tag+'.jsonl')).is_file()
    out=dict(diagnostics={},profiles={},audit={})
    for key in profiles:
        tag=profiles[key]
        if partial and not (o/f'checks/{tag}.trace.json').is_file():continue
        out['audit'][key]=chatrun(tag,'q4')
    for key,base in profiles.items():
        total=[]
        single=[]
        for suffix in ('-sse-clean','-repeat-sse-clean'):
            tag=base+suffix
            if partial and not exists(tag):continue
            out['diagnostics'][tag]=chatrun(tag,'q4')
            rows=lines('raw/'+tag+'.jsonl')
            single.append(metrics(rows))
            total+=rows
        if not total:continue
        summary=metrics(total)
        summary['rounds']=single
        out['profiles'][key]=summary
        print(key,*(str(d)+' '+str(round(summary[str(d)]['all']['median_ms']))+'ms '+' '.join(str(round(summary[str(d)][str(n)]['http_tps'],2)) for n in (32,64,128)) for d in (8192,16384)))
    if not partial:
        out["boundaries"]=boundaries()
        assert len(conditions)==18 and set(conditions)=={x['run'] for x in sensors}
        assert all(r['mode_before']==r['mode_used']==r['mode_after'] for r in conditions.values())
        assert all(0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in sensors)
        assert re.search(r'cases 114 token IDs 751273 exact f691ffe1db484d5cd29056ad67a70f2c7ff416c8a6bf11f252298efaed71f8e8', (o/'checks/tokenizer.txt').read_text())
        for key in ('stock','p27','p27gpu'):
            a=read(f'checks/api-q4-{key}.json')
            assert a==read('checks/api-q4-stock.json')
            assert [x['code'] for x in a['checks']]==['4127','8235','1796','5048','8301']
            assert all(x['text'] and x['usage']>0 for x in a['checks'])
            assert a['unauthenticated']==401 and a['stream_equal'] and a['chat'] and a['completion']
        (o/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':analyse()
