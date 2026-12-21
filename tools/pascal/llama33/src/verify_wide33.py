"""Cross-family comparisons. Keep the timings separate from the teacher-free score checks."""
import csv,json,math,re,statistics as st
from pathlib import Path
KEYS=('q2','q4','k4','k5','q8','q9','lfm25','lfm3','gemma','ministral','llama1','smol3')
def verify_wide(root,keys=KEYS,complete=True,profile='portable'):
    full=profile in ('p32','p33')
    o=root/('extra' if full else 'wide')
    def read(rel):return json.loads((o/rel).read_text())
    def lines(rel):return list(map(json.loads,(o/rel).read_text().splitlines()))
    def table(rel):
        with (o/rel).open() as f:return list(csv.DictReader(f))
    log=(o/'checks/runtime.txt').read_text()
    sensors=table('driver/sensors.csv')
    runs=table('driver/conditions.csv')
    if complete:
        profiles=('stock','p32','p33') if full else ('stock','portable')
        expected={k+'-'+p+'-chat-wide-clean' for k in keys for p in profiles}
        assert len(runs)==len(expected) and {r['run'] for r in runs}==expected=={a['run'] for a in sensors}
    result={}
    for k in keys:
        name=k+'-'+profile if full else k
        d=read(f'checks/{name}.json')
        assert d['identical'] and d['scores']==sum(c['scores'] for c in d['checks'])>0
        assert len(d['checks'])==6 and len(d['meta'])==2
        tags=[k+'-'+p+'-chat-wide-clean' for p in ('stock',profile)]
        rows=[lines('raw/'+tag+'.jsonl') for tag in tags]
        assert lines('checks/'+tags[0]+'.requests')==lines('checks/'+tags[1]+'.requests')
        for tag,raw,m in zip(tags,rows,d['meta'],strict=True):
            part=re.split(r'^[a-z][a-z0-9-]*$', ('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
            assert m['tag']==tag and re.findall(r'P20 vocab=(\d+)',part)==[str(m['vocab'])]
            assert m['vocab']==d['meta'][0]['vocab'] and 0<m['vocab']<=400000
            assert re.findall(r'offloaded (\d+)/(\d+) layers to GPU',part)==[(str(m['layers']),str(m['layers']))]
            assert m['sampler']==len(re.findall(r'P23 sampler total=',part))
            assert m['prep']==sum(map(int,re.findall(r'P33 prepared=(\d+)',part)))
            assert m['prefix']==sum(map(int,re.findall(r'P23 text hits=(\d+)',part)))
            if 'stock' in tag:assert m['sampler']==m['prep']==m['prefix']==0
            samples=[r for r in sensors if r['run']==tag]
            cond,=[r for r in runs if r['run']==tag]
            assert cond['mode_before']==cond['mode_used']==cond['mode_after']
            if full and 'stock' not in tag:
                assert m['sampler']>0 and m['prefix']>0 and (m['prep']>0)==(profile=='p33')
                assert 'P20 calls q4=' in part and 'P31 loads=' in part and 'P32 depth=' in part
                assert 'P31 restore mismatch' not in part
                plans=re.findall(r'P31 base=(\d+) shared=(\d+) skip=(\d+) gpu=(\d+) refresh=(\d+)',part)
                assert [tuple(map(int,x)) for x in plans]==[(b,73 if i==6 else 75,72,int(i>0),0) for b in (8064,16256) for i in range(7)]
                size,miss=re.findall(r'P20 calls .*? copies=173 bytes=(\d+) skips=(\d+)',part)[0]
                assert (int(miss)==0)==(int(size)==2332231680)
                assert 0<=int(miss)<173 and 0<int(size)<=2332231680
                m['skips']=int(miss)
                m['packed_bytes']=int(size)
            ts=[float(m['s']) for m in samples]
            assert ts and ts[0]<1 and all(0<b-a<=2 for a,b in zip(ts,ts[1:]))
            assert samples and 0<=float(cond['wall_s'])-float(samples[-1]['s'])<3
            assert all(0<int(r['temp_C'])<81 and int(r['free_MiB'])>=140 for r in samples)
            expected=[(dep,stage,name) for dep in (8192,16384) for stage in ('first','second','audit')
                       for name in (('kort','medium','code') if stage=='audit' else ('kort','medium'))]
            assert [(r['depth'],r['stage'],r['name']) for r in raw]==expected
            for r in raw:
                t=r['timings'];u=r['usage'];n=t['predicted_n']
                assert r['tag']==tag and t['cache_n']>0 and t['prompt_n']>0
                assert r['depth']==u['prompt_tokens']==t['cache_n']+t['prompt_n']
                assert r['limit']=={'kort':32,'medium':64,'code':96}[r['name']]
                assert 0<n==u['completion_tokens']<=r['limit'] and r['text']
                assert re.fullmatch('[a-f0-9]{64}',r['prompt_digest'])
                assert 0<t['prompt_ms']<=1000*r['deltas'][0]<=1000*r['deltas'][-1]<=1000*r['wall']
                assert math.isfinite(r['wall']) and sorted(r['deltas'])==r['deltas']
                assert 0<=t['predicted_ms']<=1000*r['wall']-t['prompt_ms']
            for r,h in zip((r for r in raw if r['stage']=='audit'),d['checks'],strict=True):
                assert (h['name'],h['depth'],h['tokens'])==(r['name'],r['depth'],r['usage']['completion_tokens'])
                assert re.fullmatch('[a-f0-9]{64}',h['sha256']) and h['scores']==m['vocab']*h['tokens']
        for a,b in zip(*rows,strict=True):
            from usage33 import accounting
            assert accounting(a,profile!='portable')==accounting(b,profile!='portable')
            for field in ('depth','stage','name','prompt_digest','limit','text','stop'):
                assert a[field]==b[field],(k,field)
        summary=result[k]=dict(info=d)
        for dep in (8192,16384):
            z=summary[str(dep)]={}
            for key,rr in zip(('stock',profile),rows,strict=True):
                group=[r for r in rr if r['depth']==dep and r['stage']!='audit']
                assert len(group)==4
                for r in group:
                    ref=next(q for q in rr if q['stage']=='audit' and q['depth']==dep and q['name']==r['name'])
                    assert r['prompt_digest']==ref['prompt_digest']
                def speed(q):
                    return sum(x['usage']['completion_tokens'] for x in q)/sum(x['wall'] for x in q)
                durations=[r['deltas'][0]*1000 for r in group]
                z[key]=dict(ttft=st.median(durations),rates=[speed([r]) for r in group],
                        short=speed(group[::2]),medium=speed(group[1::2]),all=speed(group),
                        hit=sum(speed([r])>=50 for r in group),tokens=[r['usage']['completion_tokens'] for r in group],
                        fresh=[r['timings']['prompt_n'] for r in group],
                        repeat_equal=all(r['text']==next(q['text'] for q in rr if q['stage']=='audit' and q['depth']==dep and q['name']==r['name']) for r in group))
            z['answer']=next(r['text'] for r in rows[0] if r['depth']==dep and r['name']=='code')
            z['found']=bool(re.search(r'(?<!\d)6714(?!\d)',z['answer']))
            z['exact']=z['answer'].strip()=='6714'
    return result
