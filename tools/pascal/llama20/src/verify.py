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
def stats(rows):
    result={}
    for depth in (8192,16384):
        q=[r for r in rows if r['depth']==depth and r['name']!='qa']
        assert [x['name'] for x in q]==['nl','verhaal','brief','water','night']
        assert all(len(x['ids'])==x['timings']['predicted_n']==128 for x in q)
        assert all(abs(x['rate']-127000/x['timings']['predicted_ms'])<1e-6 for x in q)
        ms=sum(x['timings']['predicted_ms'] for x in q)
        rates=[x['rate'] for x in q]
        result[str(depth)]=dict(tps=635000/ms,ms_token=ms/635,http_tps=640/sum(x['wall'] for x in q),
          rates=rates,minimum=min(rates),maximum=max(rates),above50=sum(x>=50 for x in rates))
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
    ref=read(f'checks/{model}-stock.trace.json')
    req=lines(f'checks/{tag}.requests')
    assert trace['tag']==tag and trace['finite'] and trace['identical']
    assert trace['vocab']=={'q4':248320,'gemma':262144}[model]
    assert trace['rows']==trace['equal_rows']==sum(x['generated'] for x in req)
    assert trace['scores']==trace['rows']*trace['vocab']
    assert re.fullmatch('[a-f0-9]{64}',trace['sha256']) and trace['sha256']==ref['sha256']
    assert trace['requests']==ref['requests']
    for i,(r,h) in enumerate(zip(req,trace['requests'],strict=True)):
        assert h['index']==i and h['rows']==h['equal_rows']==r['generated']==len(r['tokens'])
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
    samples=[r for r in sensors if r['run']==tag]
    cond=conditions[tag]
    assert cond['mode_before']==cond['mode_used']==cond['mode_after']
    d=stats(rows)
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
    assert bool(hooks)==opt
    if opt:
        assert len(hooks)==1
        q4,q6,q8,copies,nbytes,skips=map(int,hooks[0])
        assert q4>0 and (q6>0)==(model=='q4') and (q8>0)==(model=='gemma') and skips==0
        d['cuda']=dict(q4=q4,q6=q6,q8=q8,copies=copies,bytes=nbytes)
    if '-plus' in tag or '-lean' in tag:
        short=re.findall(r'P20 shortlist fast=(\d+) full=(\d+)',log)
        assert short
        d['shortlist']=dict(fast=sum(int(x) for x,y in short),full=sum(int(y) for x,y in short))
    if '-plus' in tag:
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
def analyse():
    result={}
    for key in ('q4','gemma'):
        baseline=lines(f'reference19/{key}.jsonl')
        validate(baseline,baseline)
        series=result[key]={'phase19':stats(baseline)}
        for path in sorted(raw.glob(key+'-*.jsonl')):
            tag=path.stem
            if '--partial' in sys.argv and not tag.endswith('-clean') and not (o/f'checks/{tag}.trace.json').exists():continue
            val=inspect(tag,key,baseline)
            series[tag.split('-',1)[1]]=val
            print(tag,*(round(val[d]['tps'],3) for d in ['8192','16384']),val['correct'],val['free'],val.get('shortlist',''),val.get('graphs',''))
        if '--partial' not in sys.argv:
            assert {'stock','stock-clean','pack','pack-clean'}<=set(series)
            for tag in series:
                if tag=='phase19':continue
                paired=tag.removesuffix('-clean')
                assert paired in series and paired+'-clean' in series
        if 'stock-clean' in series:
            for tag,a in series.items():
                for depth in ('8192','16384'):
                    for ref in ('phase19','stock-clean'):
                        a[depth]['vs_'+ref]=100*(a[depth]['tps']/series[ref][depth]['tps']-1)
    for model in ('q4','gemma'):
        for p in (o/'checks').glob('api-'+model+'-*.json'):
            api=json.loads(p.read_text())
            assert api==read('checks/api-'+model+'-stock.json')
            assert api['unauthenticated']==401 and api['stream_equal'] and api['chat'] and api['completion']
    if '--partial' not in sys.argv:(o/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':analyse()
