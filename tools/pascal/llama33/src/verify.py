"""Recompute rates and require agreement with both the baseline texts and the audited logits."""
if not __debug__:raise SystemExit('Run Python without optimization')
from pathlib import Path
from verify_wide33 import verify_wide
from points31 import points31, cuts
from fine31 import offsets as edits
import os,json,re,csv,hashlib,sys,math,statistics as st
o=Path(os.environ['O'])
def read(p):return json.loads((o/p).read_text())
from functools import lru_cache
@lru_cache(maxsize=None)
def lines(p):
    # The repeat uses the same archived reference and original score runs.
    path=o/p
    if o.name=='repeat' and (p.startswith('reference/') or
        p in ('raw/q4-stock-chat.jsonl','raw/q4-stock-chat-mix.jsonl',
              'checks/q4-stock-chat.requests','checks/q4-stock-chat-mix.requests')):
        path=o.parent/p
    return list(map(json.loads,path.read_text().splitlines()))
def sha(p):return hashlib.sha256((o/p).read_bytes()).hexdigest()
def use(folder):
    global o,raw,sensors,conditions,runtime
    o=folder
    lines.cache_clear()
    raw=o/'raw'
    sensors=list(csv.DictReader((o/'driver/sensors.csv').open()))
    conditions={r['run']:r for r in csv.DictReader((o/'driver/conditions.csv').open())}
    runtime=(o/'checks/runtime.txt').read_text()
use(o)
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
    mix='-mix' in tag
    if mix:base+='-mix'
    ref=read(f'checks/{base}.trace.json')
    req=lines(f'checks/{tag}.requests')
    assert trace['tag']==tag and trace['finite'] and trace['identical']
    assert trace['vocab']=={'q4':248320,'q9':248320}[model]
    assert (800 if mix else 992)==trace['rows']==trace['equal_rows']==sum(x['generated'] for x in req)
    assert trace['scores']==trace['rows']*trace['vocab']
    assert re.fullmatch('[a-f0-9]{64}',trace['sha256']) and trace['sha256']==ref['sha256']
    assert trace['requests']==ref['requests']
    for prev in (('phase27-mix','phase28-mix','phase29-mix','phase30-mix','phase31-mix','phase32-mix') if mix else ('phase22','phase23','phase24','phase25','phase26','phase27','phase28','phase29','phase30','phase31','phase32')):
        old=read('reference/'+prev+'.trace.json')
        assert old['identical'] and old['finite'] and old['rows']==old['equal_rows']==trace['rows']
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
    elapsed=[(float(a),int(b)) for a,b in re.findall(r'prompt eval time =\s+([0-9.]+) ms /\s+(\d+) tokens',log)]
    assert len(elapsed)==len(req),(tag,len(elapsed),len(req))
    d['fill']=[ms for (ms,n),r in zip(elapsed,req) if r['limit']==1]
    assert len(d['fill'])==16 and min(d['fill'])>0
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
        depths=[8192,16384]
        assert not hits,(tag,hits)
        bpe=re.findall(r'P22 tokenizer hits=(\d+) misses=(\d+)',log)
        assert len(bpe)==1 and min(map(int,bpe[0]))>0
        d['tokenizer_hits'],d['tokenizer_misses']=map(int,bpe[0])
        d['reuse']=len(hits)
        d['boundary']=128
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
        d['side']=points(log,tag)
        assert d['side']['packed']==d['cuda']['bytes']
        rows=lines('raw/'+tag+'.jsonl')
        assert [x['timings']['prompt_n'] for x in rows]==[128-n for b,c,n in d['side']['plans']]
    return d

def points(log,tag):
    side=points31(log,tag)
    hits=[list(map(int,x)) for x in re.findall(
        r'P32 depth=(\d+) launches=(\d+) captures=(\d+) verified=(\d+) misses=(\d+) splits=(\d+)',log)]
    if '-p32-' in tag or '-p33-' in tag:
        assert [x[0] for x in hits]==[8192,16384],(tag,hits)
        for depth,total,captured,checked,misses,splits in hits:
            assert misses==0 and splits==15 and total>0 and total%8==captured%8==0,(tag,hits)
            requests=25 if tag.endswith('-fine') else 13 if tag.endswith('-boundary') else 8 if '-mix' in tag else 5
            assert total-captured==8*requests and captured in (8*requests,8*(requests-1)),(tag,hits)
            assert 0<captured<total and checked==(0 if tag.endswith('-clean') else total-captured),(tag,hits)
        side['decode']=hits
    else:assert not hits
    return side

def recurrent(tag,log):
    raw=re.findall(r'P25 GDN split=(\d+) direct=(\d+) short=(\d+) other=(\d+)',log)
    assert len(raw)==1,(tag,raw)
    split,direct,short,other=map(int,raw[0])
    assert split>0 and short>0 and direct==other==0
    d=dict(gdn=dict(split=split,direct=direct,short=short,other=other))
    mirror=re.findall(r'P25 mirror saved=(\d+) hits=(\d+) skipped=(\d+) bytes=(\d+)',log)
    assert not mirror
    fusion=re.findall(r'P26 FFN planned=(\d+) fused=(\d+) checked=(\d+) small=(\d+)',log)
    assert len(fusion)==1
    planned,done,checked,small=map(int,fusion[0])
    assert planned==done and 0<small<done and checked==(done if not tag.endswith("-clean") else 0)
    d['fusion']=dict(done=done,small=small,checked=checked)
    if '-p33-' in tag:
        packed=list(map(int,re.findall(r'P33 prepared=(\d+)',log)))
        full=list(map(int,re.findall(r'P33 full=(\d+)',log)))
        assert packed==[0 if '-nopack-' in tag else split],(tag,packed,split)
        assert len(full)==1 and 0<full[0]<done-small,(tag,full)
        d['fusion'].update(prepared=packed[0],full=full[0])
    return d
def chatrun(tag,model):
    rows=lines(f'raw/{tag}.jsonl')
    mix='-mix' in tag
    stock=model+'-stock-chat'+('-mix' if mix else '')
    base=lines(f'raw/{stock}.jsonl')
    req=lines(f'checks/{tag}.requests')
    assert req==lines(f'checks/{stock}.requests') and len(req)==(33 if mix else 27)
    if not mix:assert req==lines('reference/phase22.requests')
    assert all(x['limit']==x['generated'] for x in req) and req[0]['limit']==16 and [r['depth'] for r in req if r['limit']==1]==list(range(1024,16385,1024))
    events=[e for e in req if e['limit']>16]
    layout=[('nl',128),('verhaal',128),('night',128),('kort',32),('medium',64)]
    if mix:layout=[('nl',32),('verhaal',64),('night',32),('kort',64),('medium',32),('birds',64),('wolken',32),('sneeuw',64)]
    assert [(r['depth'],r['name'],r['limit']) for r in rows]==[(d,name,n) for d in (8192,16384) for name,n in layout]
    for r,b,e in zip(rows,base,events,strict=True):
        t=r['timings']
        assert math.isfinite(r['wall']) and r['wall']*1000>=t['prompt_ms']+t['predicted_ms']>0
        assert t['prompt_ms']>0 and t['predicted_ms']>0
        assert abs(t['prompt_per_second']*t['prompt_ms']/1000-t['prompt_n'])<.01
        assert r['tag']==tag and r['text']==b['text']==e['text'] and r['stop']==b['stop']=='length'
        assert t['prompt_n'] in ((128,) if '-stock-' in tag else (128,)+tuple(128-x for x in cuts(tag))) and t['cache_n']+t['prompt_n']==r['depth']==r['usage']['prompt_tokens']==e['depth']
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
        for prev in (() if mix else ('q4-p27-chat-sse-clean','q4-p27-chat-repeat-sse-clean','q4-p28-chat-sse-clean','q4-p28-chat-repeat-sse-clean','q4-p29-chat-sse-clean','q4-p29-chat-repeat-sse-clean','q4-p30-chat-sse-clean','q4-p30-chat-repeat-sse-clean')):
            old=next(x for x in lines(f'reference/{prev}.jsonl') if x['depth']==r['depth'] and x['name']==r['name'])
            assert old['prompt_digest']==r['prompt_digest'] and old['text']==r['text'] and old['limit']==r['limit']
    return attach(tag,model,req,{})

def metrics(rows):
    results={}
    for d in (8192,16384):
        q=[r for r in rows if r['depth']==d]
        out=results[str(d)]={str(n):rates([r for r in q if r['limit']==n]) for n in (32,64,128) if any(r['limit']==n for r in q)}
        if q[0]['deltas']:
            out['all']=latency(q)
            out['short']=latency([r for r in q if r['limit']<=64])
    return results

profiles={k:'q4-'+k+'-chat' for k in ('stock','p32','p33')}
def boundaries(fine=False):
    mode='fine' if fine else 'boundary'
    base='q4-stock-chat-'+mode
    refs=lines('checks/'+base+'.requests')
    results={}
    for key in profiles:
        tag='q4-'+key+'-chat-'+mode
        tr=read('checks/'+tag+'.trace.json')
        req=lines('checks/'+tag+'.requests')
        rows=lines('raw/'+tag+'.jsonl')
        offsets=edits if fine else [0,31,32,63,64,96,123,-256,64,32,124,125,126,127]
        assert req==refs and len(req)==17+2*len(offsets)
        assert [x['limit'] for x in req]==[16]+([1]*8+[4]*len(offsets))*2
        assert [x['depth'] for x in req]==[50]+list(range(1024,8193,1024))+[8192]*len(offsets)+list(range(9216,16385,1024))+[16384]*len(offsets)
        for x,y in zip(rows,lines('raw/'+base+'.jsonl'),strict=True):
            for field in ('depth','index','offset','old','new','tokens','text'):assert x[field]==y[field]
        assert [(r['depth'],r['offset']) for r in rows]==[(d,z) for d in (8192,16384) for z in offsets]
        for x,r in zip([x for x in req if x['limit']==4],rows,strict=True):
            assert r['depth']==r['cache']+r['fresh']==x['depth']
            assert r['cache']<=r['index']
        expected=[128]*7+[1028,128,128]+[4]*4 if tag==base else [128,128,96,96,64,64,64,1028,128,96,96,4,4,4]
        if fine and key=='stock':expected=[128]*len(offsets)
        if key=='stock':assert [r['fresh'] for r in rows]==expected*2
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
        prev=read('reference/phase32-'+mode+'.trace.json')
        assert prev['finite'] and prev['identical'] and prev['sha256']==tr['sha256'] and prev['requests']==tr['requests']
        if not fine:
            earlier=read('reference/phase30-boundary.trace.json')
            assert earlier['sha256']==tr['sha256'] and earlier['requests']==tr['requests']
        if tag!=base:
            side=points(log,tag)
            results[tag].update(side=side,**recurrent(tag,log))
            if key!='stock':
                plan=iter(side['plans'])
                for r in rows:
                    if r['offset']==-256:assert r['fresh']==1028
                    elif r['offset']>=124:assert r['fresh']==4
                    else:
                        b,c,n=next(plan)
                        assert r['depth']==b+128 and r['offset']==c and r['fresh']==128-n
                assert next(plan,None) is None
                if fine:assert set(cuts(tag))<=set(n for _,_,n in side['plans'])
    return results

def repeat(original):
    from process33 import monitor,csvrows
    root=o
    result=dict(processes={},diagnostics={},combined={},extra={})
    try:
        use(root/'repeat')
        assert len(conditions)==len(csvrows(o/'driver/conditions.csv'))==9
        for key,base in profiles.items():
            total=[]
            for suffix in ('-sse-clean','-repeat-sse-clean','-mix-sse-clean'):
                tag=base+suffix
                result['diagnostics'][tag]=chatrun(tag,'q4')
                result['processes'][tag]=monitor(o,tag)
                total+=lines('raw/'+tag+'.jsonl')
            result['combined'][key]=metrics(total)
        assert set(conditions)=={x['run'] for x in sensors}==set(result['diagnostics'])
        for profile in ('p32','p33'):
            wide=verify_wide(o,['q4'],profile=profile)['q4']
            assert wide['info']['checks']==original['extra'][profile]['info']['checks']
            result['extra'][profile]=wide
        for profile in profiles:
            tag='q4-'+profile+'-chat-wide-clean'
            result['processes'][tag]=monitor(o/'extra',tag)
    finally:
        use(root)
    return result

def analyse():
    partial='--partial' in sys.argv
    def exists(tag):return (raw/(tag+'.jsonl')).is_file()
    out=dict(diagnostics={},profiles={},audit={},mix={},combined={})
    for key,base in profiles.items():
        total=[]
        for suffix in ('','-mix'):
            tag=base+suffix
            if partial and not (o/f'checks/{tag}.trace.json').is_file():continue
            out['audit'][key+suffix]=chatrun(tag,'q4')
        for suffix in ('-sse-clean','-repeat-sse-clean','-mix-sse-clean'):
            tag=base+suffix
            if partial and not exists(tag):continue
            out['diagnostics'][tag]=chatrun(tag,'q4')
            rows=lines('raw/'+tag+'.jsonl')
            if '-mix' in tag:out['mix'][key]=metrics(rows)
            else:total+=rows
        if not total:continue
        out['profiles'][key]=metrics(total)
        if key in out['mix']:
            out['combined'][key]=metrics(total+lines('raw/'+base+'-mix-sse-clean.jsonl'))
        for series in ('profiles','mix','combined'):
            if key not in out[series]:continue
            summary=out[series][key]
            print(key,series,*(d+' '+' '.join(str(round(summary[d][str(n)]['http_tps'],2)) for n in (32,64)) for d in ('8192','16384')))
    if not partial:
        ctrl='q4-p33-chat-nopack-mix-sse-clean'
        out['control']=chatrun(ctrl,'q4')
        out['control_rates']=metrics(lines('raw/'+ctrl+'.jsonl'))
        out['wide']=verify_wide(o)
        out['extra']={}
        for profile in ('p32','p33'):
            full=verify_wide(o,['q4'],profile=profile)['q4']
            assert full['info']['checks']==out['wide']['q4']['info']['checks']
            extra=lines('extra/raw/q4-stock-chat-wide-clean.jsonl')
            wide=lines('wide/raw/q4-stock-chat-wide-clean.jsonl')
            for x,y in zip(extra,wide,strict=True):
                for f in ('name','depth','stage','text','prompt_digest','limit','usage','stop'):
                    assert x[f]==y[f]
            out['extra'][profile]=full
        out["boundaries"]=boundaries()
        out["fine"]=boundaries(True)
        runs=set(out['diagnostics'])|{'api-q4-stock','api-q4-p33'}|set(out['fine'])
        for base in profiles.values():
            runs.update({base,base+'-mix',base+'-boundary'})
        assert len(list(csv.DictReader((o/'driver/conditions.csv').open())))==len(conditions)
        runs.add(ctrl)
        assert len(conditions)==24 and set(conditions)=={x['run'] for x in sensors}==runs
        for tag,cond in conditions.items():
            samples=[float(x['s']) for x in sensors if x['run']==tag]
            assert samples[0]<1 and 0<=float(cond['wall_s'])-samples[-1]<3
            assert all(0<b-a<=2 for a,b in zip(samples,samples[1:])),tag
        assert all(r['mode_before']==r['mode_used']==r['mode_after'] for r in conditions.values())
        assert all(0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in sensors)
        assert re.search(r'cases 114 token IDs 751273 exact f691ffe1db484d5cd29056ad67a70f2c7ff416c8a6bf11f252298efaed71f8e8', (o/'checks/tokenizer.txt').read_text())
        for key in ('stock','p33'):
            a=read(f'checks/api-q4-{key}.json')
            assert a==read('checks/api-q4-stock.json')
            assert [x['code'] for x in a['checks']]==['4127','8235','1796','5048','8301']
            assert all(x['text'] and x['usage']>0 for x in a['checks'])
            assert a['unauthenticated']==401 and a['stream_equal'] and a['chat'] and a['completion']
        out['repeat']=repeat(out)
        (o/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':analyse()
