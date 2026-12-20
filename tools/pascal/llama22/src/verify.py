"""Recompute rates and require agreement with both the baseline texts and the audited logits."""
if not __debug__:raise SystemExit('Run Python without optimization')
from pathlib import Path
import os,json,re,csv,hashlib,sys,math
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
    if opt and model=='q9':
        device=re.findall(r'P21 device packs=(\d+) restores=(\d+) live=(\d+) q4=(\d+) q6=(\d+)',log)
        assert len(device)==1
        packs,back,live,q4,q6=map(int,device[0])
        assert packs==back+live and back>0 and live in (0,173) and (packs%173==0 or '-p22-' in tag) and q4>0 and q6>0
        d['cuda']=dict(packs=packs,restored=back,live=live,q4=q4,q6=q6)
    if '-p22-' in tag:
        hits=re.findall(r'P22 reused checkpoint=(\d+) tail=(\d+) hits=(\d+)',log)
        assert [tuple(map(int,x)) for x in hits]==[(d-128,128,i+1) for i,d in enumerate([8192]*5+[16384]*5)],tag
        bpe=re.findall(r'P22 tokenizer hits=(\d+) misses=(\d+)',log)
        assert len(bpe)==1 and min(map(int,bpe[0]))>0
        d['tokenizer_hits'],d['tokenizer_misses']=map(int,bpe[0])
        d['reuse']=len(hits)
        d['boundary']=int(hits[0][1])
        if model=='q9':
            count=re.findall(r'P22 kept_head=(\d+)',log)
            assert len(count)==1 and int(count[0])>0
            d['kept_head']=int(count[0])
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
def chatrun(tag,model):
    rows=lines(f'raw/{tag}.jsonl')
    base=lines(f'raw/{model}-stock-chat.jsonl')
    req=lines(f'checks/{tag}.requests')
    assert req==lines(f'checks/{model}-stock-chat.requests') and len(req)==27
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
        assert t['prompt_n']==128 and t['cache_n']+t['prompt_n']==r['depth']==r['usage']['prompt_tokens']==e['depth']
        assert t['predicted_n']==r['usage']['completion_tokens']==e['generated']==r['limit']==e['limit']
        assert r['prompt_digest']==b['prompt_digest']==e['digest']
        assert not t.get('draft_n',0) and t['cache_n']>0
        assert abs(t['predicted_per_second']*t['predicted_ms']/1000-(t['predicted_n']-1))<.01
        if model=='q4' and r['limit']==128:
            old=next(x for x in lines('reference/phase21-4b.jsonl') if x['depth']==r['depth'] and x['name']==r['name'])
            assert old['prompt_digest']==r['prompt_digest'] and old['text']==r['text']
    data={str(d):{str(n):rates([r for r in rows if r['depth']==d and r['limit']==n]) for n in (128,64,32)}
          for d in (8192,16384)}
    return attach(tag,model,req,data)
def analyse():
    result={}
    partial='--partial' in sys.argv
    for model in ('q4','q9'):
        series=result[model]={}
        for profile in ('stock','stock-clean','p21-clean','p22','p22-clean'):
            tag=model+'-'+profile.split('-')[0]+'-chat'+('-clean' if profile.endswith('-clean') else '')
            if partial and (not (raw/(tag+'.jsonl')).exists() or ('clean' not in tag and not (o/f'checks/{tag}.trace.json').exists())):continue
            val=chatrun(tag,model)
            series[profile]=val
            print(tag,*(round(val[d]['128']['http_tps'],3) for d in ['8192','16384']),val['free'])
        if model=='q4':
            for pr in ('p21','p22'):
                tag=f'q4-{pr}-chat-repeat-clean'
                if partial and not (raw/(tag+'.jsonl')).exists():continue
                repeated=chatrun(tag,model)
                main=series[pr+'-clean']
                both=lines(f'raw/q4-{pr}-chat-clean.jsonl')+lines(f'raw/{tag}.jsonl')
                for d in ('8192','16384'):
                    for n in ('128','64','32'):
                        observations=[r for r in both if r['depth']==int(d) and r['limit']==int(n)]
                        combined=rates(observations)
                        combined['run_tps']=[a[d][n]['http_tps'] for a in (main,repeated)]
                        main[d][n]=combined
                main['free']=min(main['free'],repeated['free'])
                main['temp']=max(main['temp'],repeated['temp'])
                main['thermal_us']+=repeated['thermal_us']
                main['repeat_responses']=repeated['responses_sha256']
                # Keep the second run's independent counters alongside the
                # first run's. Rates, thermal time and sensor extrema are pooled.
                main['repeat_counters']={k:v for k,v in repeated.items() if not k.isdigit()}
        if not partial:
            assert len(series)==5
            api=read('checks/api-'+model+'-stock.json')
            assert api==read('checks/api-'+model+'-p22.json')
            assert api['unauthenticated']==401 and api['stream_equal'] and api['chat'] and api['completion']
            for d in ('8192','16384'):
                for n in ('32','64','128'):
                    a=series['p22-clean'][d][n]
                    for ref in ('stock-clean','p21-clean'):
                        for metric in ('tps','http_tps','prompt_ms','wall_ms'):
                            a[metric+'_vs_'+ref]=100*(a[metric]/series[ref][d][n][metric]-1)
    if not partial:(o/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':analyse()
