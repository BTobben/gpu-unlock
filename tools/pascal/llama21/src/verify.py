"""Recompute rates and require agreement with both the baseline texts and the audited logits."""
if not __debug__:raise SystemExit('Run Python without optimization')
from pathlib import Path
import os,json,re,csv,hashlib,sys
o=Path(os.environ['O'])
def read(p):return json.loads((o/p).read_text())
def lines(p):return list(map(json.loads,(o/p).read_text().splitlines()))
def sha(p):return hashlib.sha256((o/p).read_bytes()).hexdigest()
raw=o/'raw'
sensors=list(csv.DictReader((o/'driver/sensors.csv').open()))
conditions={r['run']:r for r in csv.DictReader((o/'driver/conditions.csv').open())}
runtime=(o/'checks/runtime.txt').read_text()
manifest=read('src/modern.json')
def rates(q):
    n=sum(x['timings']['predicted_n'] for x in q)
    ms=sum(x['timings']['predicted_ms'] for x in q)
    sec=sum(x['wall'] for x in q)
    prompt=sum(x['timings']['prompt_ms'] for x in q)
    assert all(0<r['timings']['predicted_ms']<r['wall']*1000 and r['timings']['prompt_ms']>0 for r in q)
    gen=[(r['timings']['predicted_n']-1)*1000/r['timings']['predicted_ms'] for r in q]
    wall=[r['timings']['predicted_n']/r['wall'] for r in q]
    return dict(tokens=n,requests=len(q),tps=(n-len(q))*1000/ms,http_tps=n/sec,
        rates=gen,http_rates=wall,http_above50=sum(r>=50 for r in wall),above50=sum(r>=50 for r in gen),
        prompt_ms=prompt/len(q),other_ms=(sec*1000-prompt-ms)/len(q),wall_ms=1000*sec/len(q),
        input_tokens=[r['timings']['prompt_n'] for r in q],predicted_ms=ms/len(q))
def stats(rows):
    result={}
    for depth in (8192,16384):
        q=[r for r in rows if r['depth']==depth and r['name']!='qa']
        assert [x['name'] for x in q]==['nl','verhaal','brief','water','night']
        assert all(len(x['ids'])==x['timings']['predicted_n']==128 for x in q)
        assert all(abs(x['rate']-127000/x['timings']['predicted_ms'])<1e-6 for x in q)
        result[str(depth)]=rates(q)
    qa=[r for r in rows if 'expected' in r]
    assert len(qa)==17 and all(r['ok']==(r['text'].strip(' .!\n').casefold()==r['expected'].casefold()) for r in qa)
    result['correct']=sum(x['ok'] for x in qa)
    return result
def validate(rows,baseline):
    assert len(rows)==len(baseline)==27
    for a,b in zip(rows,baseline,strict=True):
        assert a['timings']['prompt_n']+a['timings']['cache_n']==a['depth']
        assert not a['timings'].get('draft_n',0) and a['timings']['predicted_n']==len(a['ids'])
        for key in ('model','depth','name','query','expected','ok','ids','text','prompt_digest','extended','template'):
            assert a.get(key)==b.get(key),(a.get('tag'),key,a['name'])
def verify_trace(tag,model):
    trace=read(f'checks/{tag}.trace.json')
    base=model+'-stock'+('-chat' if '-chat' in tag else '')
    ref=read(f'checks/{base}.trace.json')
    req=lines(f'checks/{tag}.requests')
    assert trace['tag']==tag and trace['finite'] and trace['identical']
    assert trace['vocab']=={'q4':248320,'q9':248320}[model]
    assert trace['rows']==trace['equal_rows']==sum(x['generated'] for x in req)
    assert trace['scores']==trace['rows']*trace['vocab']
    assert re.fullmatch('[a-f0-9]{64}',trace['sha256']) and trace['sha256']==ref['sha256']
    assert trace['requests']==ref['requests']
    for i,(r,h) in enumerate(zip(req,trace['requests'],strict=True)):
        assert h['index']==i and h['rows']==h['equal_rows']==r['generated']
        if r['tokens'] is None:assert '-chat' in tag and r['limit'] in (128,512)
        else:assert r['generated']==len(r['tokens'])
        assert h['max_abs']==0 and h['first_difference'] is None and h['prompt']==r['digest'] and h['depth']==r['depth']
    return {k:v for k,v in trace.items() if k!='requests'}
def inspect(tag,model,baseline):
    rows=lines(f'raw/{tag}.jsonl')
    validate(rows,baseline)
    assert all(r['tag']==tag for r in rows)
    req=lines(f'checks/{tag}.requests')
    assert req==lines(f'checks/{model}-stock.requests')
    assert len(req)==44+sum(bool(r.get('extended')) for r in rows)
    assert [r['depth'] for r in req if r['limit']==1]==list(range(1024,16385,1024))
    it=iter(r for r in req[1:] if r['limit']!=1)
    for r in rows:
        for response in ([r,r['extended']] if r.get('extended') else [r]):
            event=next(it)
            assert event['digest']==r['prompt_digest'] and event['tokens']==response['ids'] and event['text']==response['text']
    assert next(it,None) is None
    return attach(tag,model,req,stats(rows))
def attach(tag,model,req,d):
    samples=[r for r in sensors if r['run']==tag]
    cond=conditions[tag]
    assert cond['mode_before']==cond['mode_used']==cond['mode_after']
    d.update(temp=max(int(r['temp_C']) for r in samples),free=min(int(r['free_MiB']) for r in samples),
             thermal_us=int(cond['thermal_us']),wall_s=float(cond['wall_s']),requests=len(req),responses_sha256=sha(f'checks/{tag}.requests'))
    assert d['temp']<81 and d['free']>=140
    log=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+runtime).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
    offload=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',log)
    assert len(offload)==1 and offload[0][0]==offload[0][1]
    d['gpu_layers']=int(offload[0][0])
    assert 'flash_attn' in log and 'enabled' in log
    opt='-stock' not in tag
    hooks=re.findall(r'P20 calls q4=(\d+) q6=(\d+) q8=(\d+) copies=(\d+) bytes=(\d+) skips=(\d+)',log)
    assert bool(hooks)==(opt and model=='q4')
    if hooks:
        assert len(hooks)==1
        q4,q6,q8,copies,nbytes,skips=map(int,hooks[0])
        assert q4>0 and q6>0 and q8==0 and copies==173
        d['cuda']=dict(q4=q4,q6=q6,copies=copies,bytes=nbytes,skips=skips)
        if '-new' in tag:
            extra=re.findall(r'P21 extra copies=(\d+) q5=(\d+) q41=(\d+)',log)
            assert len(extra)==1
            count,a,b=map(int,extra[0])
            assert count==28 and a>0 and b>0
            d['extra']=dict(copies=count,q5=a,q41=b)
    if opt and model=='q9':
        device=re.findall(r'P21 device packs=(\d+) restores=(\d+) live=(\d+) q4=(\d+) q6=(\d+)',log)
        assert len(device)==1
        packs,back,live,q4,q6=map(int,device[0])
        assert packs==back+live and back>0 and live in (0,173) and packs%173==0 and q4>0 and q6>0
        d['cuda']=dict(packs=packs,restored=back,live=live,q4=q4,q6=q6)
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
    return d
def chatrun(tag):
    rows=lines(f'raw/{tag}.jsonl')
    base=lines('raw/q4-stock-chat.jsonl')
    req=lines(f'checks/{tag}.requests')
    assert req==lines('checks/q4-stock-chat.requests') and len(req)==25
    events=[e for e in req if e['limit']>16]
    assert [(r['depth'],r['name']) for r in rows]==[(d,n) for d in (8192,16384) for n in ('nl','verhaal','night','lang')]
    for r,b,e in zip(rows,base,events,strict=True):
        t=r['timings']
        assert r['tag']==tag and r['text']==b['text']==e['text'] and r['stop']==b['stop']
        assert t['cache_n']+t['prompt_n']==r['depth']==r['usage']['prompt_tokens']==e['depth']
        assert 0<t['predicted_n']==r['usage']['completion_tokens']==e['generated']<=r['limit']==e['limit']
        assert r['prompt_digest']==b['prompt_digest']==e['digest']
        assert not t.get('draft_n',0) and r['limit']==(512 if r['name']=='lang' else 128)
    data={str(d):{str(n):rates([r for r in rows if r['depth']==d and r['limit']==n]) for n in (128,512)}
          for d in (8192,16384)}
    return attach(tag,'q4',req,data)
def analyse():
    result={}
    partial='--partial' in sys.argv
    for key in ('q4','q9'):
        baseline=lines(f'reference/{key}.jsonl')
        validate(baseline,baseline)
        if key=='q4' and (o/'checks/q4-stock.trace.json').exists():
            old=read('reference/q4-plus.trace.json')
            now=read('checks/q4-stock.trace.json')
            assert old['identical'] and old['sha256']==now['sha256'] and old['requests']==now['requests']
        ref='phase20' if key=='q4' else 'phase19'
        assert all(r['tag']==('q4-plus-clean' if key=='q4' else 'q9') for r in baseline)
        series=result[key]={ref:stats(baseline)}
        for path in sorted(raw.glob(key+'-*.jsonl')):
            tag=path.stem
            if partial and not tag.endswith('-clean') and not (o/f'checks/{tag}.trace.json').exists():continue
            val=chatrun(tag) if '-chat' in tag else inspect(tag,key,baseline)
            profile=tag.split('-',1)[1]
            series[profile]=val
            print(tag,*(round((val[d]['128'] if '-chat' in tag else val[d])['http_tps'],3) for d in ['8192','16384']),val['free'])
        if not partial:
            required={ref,'stock','stock-clean','new','new-clean'}
            if key=='q4':required.update(['plus-clean','stock-chat','new-chat','stock-chat-clean','plus-chat-clean','new-chat-clean'])
            assert required==set(series),(required,set(series))
        if 'stock-clean' in series:
            for tag,a in series.items():
                if 'chat' in tag:continue
                for depth in ('8192','16384'):
                    for other in (ref,'stock-clean','plus-clean'):
                        if other not in series:continue
                        for metric in ('tps','http_tps'):
                            a[depth][metric+'_vs_'+other]=100*(a[depth][metric]/series[other][depth][metric]-1)
    if not partial:
        for model in ('q4','q9'):
            api=read('checks/api-'+model+'-stock.json')
            assert api==read('checks/api-'+model+'-new.json')
            assert api['unauthenticated']==401 and api['stream_equal'] and api['chat'] and api['completion']
        (o/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':analyse()
