"""Check traces, proposal counts, dispatch and actual test binaries."""
import os,json,re,csv,hashlib,statistics
from pathlib import Path
o=Path(os.environ['O'])
def obj(name):return json.loads((o/name).read_text())
summary=obj('summary.json')
runs=summary['pooled']
new=['duo','base','fast','trio','pair','pick']
mode={k:('neural' if k in ('trio','pair') else 'single') for k in new}
tags=['stock']+new
assert sorted(runs)==sorted(tags)
raw={k:[json.loads(s) for s in (o/'raw'/(k+'.jsonl')).read_text().splitlines()] for k in tags}
trace={k:obj('checks/'+k+'.trace.json') for k in tags}
checks={}
for k in tags:
    t=trace[k]
    assert len(t['requests'])==44 and t['rows']==16+sum(z['timings']['predicted_n'] for z in raw[k])
    assert t['finite'] and t['scores']==152064*t['rows'] and t['tag']==k
    assert t['equal']==(t['sha256']==trace['stock']['sha256'])
    for a,b in zip(t['requests'],trace['stock']['requests'],strict=True):
        assert a['request']==b['request'] and a['equal']==(a['sha256']==b['sha256'])
    assert t['equal']==all(a['equal'] for a in t['requests'])
    checks[k]=dict(equal_logits=t['equal'],identical_score_rows=t['identical_rows'],
        rows=t['rows'],scores=t['scores'],equal_texts=sum(a['ids']==b['ids'] and a['text']==b['text'] for a,b in zip(raw[k],raw['stock']) if 'ids' in a),
        equal_short=sum(a['text']==b['text'] for a,b in zip(raw[k],raw['stock']) if 'expected' in a),
        correct=sum(a.get('ok',False) for a in raw[k]))
assert all(checks[k]['equal_logits'] and checks[k]['equal_texts']==10 and checks[k]['equal_short']==17 for k in tags)
assert all(v.get('kv','f16')=='f16' and not v['timings'].get('draft_n',0) for k in ('stock',) for v in raw[k])
for name in tags:
    assert all(v.get('kv','f16')=='f16' for v in raw[name])
runtime=(o/'checks/runtime.txt').read_text()

used={};predict={}
for tag in tags[1:]:
    section=re.split(r'^(?:stock|base|pick|fast|pair|duo|trio|matrix|replica|validation|recheck|api-[a-z]+)$',runtime.split('\n'+tag+'\n',1)[1],flags=re.M)[0]
    result=re.search(r'P15 q4=(\d+),(\d+),(\d+) shared_head=(\d+) split=(\d+) grouped=(\d+),(\d+),(\d+)',section)
    assert result,tag
    assert 'P17 modes=15,18,18' in section
    a,b,c,h,f,x,y,z=map(int,result.groups())
    assert a and x and b and h and y and (c>0)==(z>0)==(mode[tag]=='neural')
    used[tag]=dict(q4_calls=[a,b,c],head_calls=h,split_calls=f,grouped_attention_calls=[x,y,z])
    if tag in ('base','pick','fast','pair'):
        greedy=tag!='base'
        small=tag in ('fast','pair')
        assert f'P18 head=6,6,4 small={int(small)} greedy={int(greedy)}' in section
        assert 'P14 pack tensors=197' in section and 'P14 restore tensors=197' in section
        gpu,host=map(int,re.search(r'P18 sampler backend=(\d+) host=(\d+)',section).groups())
        counts=list(map(int,re.search(r'P18 proposal_q4=(\d+),(\d+)',section).groups()))
        assert (gpu>0)==greedy and (host>0)!=greedy and (sum(counts)>0)==small
        used[tag].update(backend_choices=gpu,host_choices=host,draft_q4=counts)
    assert 'P16 draft loaded mode='+mode[tag] in section
    # The server reports the previous request at the next begin() or exit.
    events=re.findall(r'P16 steps=(\d+) refresh=(\d+) discard=(\d+) ms=([\d.]+) widths=([\d,]+) accepted=([\d,]+)',section)
    timed=[e for e in events if sum(map(int,e[4].split(',')))>40]
    rows=[r for r in raw[tag] if 'ids' in r]
    assert len(timed)==len(rows)==10,(tag,len(timed))
    predict[tag]={}
    for depth in (8192,16384):
        entries=[]
        for r,(calls,rebuild,discard,ms,w,hist) in zip(rows,timed):
            if r['depth']!=depth:continue
            w0,w1,w2,w3=map(int,w.split(','))
            h0,h1,h2,h3=map(int,hist.split(','))
            t=r['timings']
            assert w3==h3==0 and w1+2*w2==t['draft_n'] and h1+2*h2==t['draft_n_accepted']
            assert h0+h1+h2==w1+w2 and h2<=w2
            steps=127-h1-2*h2
            assert 0<=steps-(w0+w1+w2)<=1
            assert int(calls)>=w0+w1+2*w2 and 0<float(ms)<t['predicted_ms']
            entries.append(dict(name=r['name'],target_steps=steps,draft_calls=int(calls),draft_ms=float(ms),discarded=int(discard),refresh=int(rebuild),
              no_proposal=steps-w1-w2,width1=w1,width2=w2,accepted_first=h1+h2,accepted_second=h2,zero_accepted=h0))
        def total(k):return sum(r[k] for r in entries)
        a=runs[tag][str(depth)]['all']
        assert total('target_steps')==a['steps'] and total('accepted_first')+total('accepted_second')==a['accepted']
        assert len(entries)==5 and (total('width2')==0)==(mode[tag]=='single')
        predict[tag][depth]=dict(requests=entries,**{k:total(k) for k in entries[0] if k!='name'},
           ms_per_step_draft=total('draft_ms')/a['steps'],ms_per_step_rest=(a['ms']-total('draft_ms'))/a['steps'],
           tps_without_draft_cost=635000/(a['ms']-total('draft_ms')))
for newtag,old in [('base','duo')]:
    for a,b in zip(raw[newtag],raw[old],strict=True):
        for key in ['draft_n','draft_n_accepted']:assert a['timings'].get(key)==b['timings'].get(key)
    for d in (8192,16384):
        for key in ('target_steps','draft_calls','accepted_first','accepted_second'):
            assert predict[newtag][d][key]==predict[old][d][key]
from kernels import kernel_stats
kernels=kernel_stats(o)
api_tags=['api-'+k for k in tags[1:]]
for f in api_tags:
    api=obj('checks/'+f+'.json')
    assert api['stream_equal'] and api['missing_key']==401 and api['temperature_06_no_draft']
    assert api['chat']==obj('checks/api-duo.json')['chat']
    assert api['draft']>0
cond=list(csv.DictReader((o/'driver/conditions.csv').open()))
assert {row['run'] for row in cond}==set(tags+api_tags+['matrix','replica','validation','recheck'])
assert all(r['mode_after']==r['mode_before']==r['mode_used'] for r in cond)
for row in summary['telemetry'].values():assert row['max_temp']<81 and row['min_free']>=140
assert all(hashlib.sha256((o/'linux-x64'/f).read_bytes()).hexdigest()==h for h,f in (s.split() for s in (o/'linux-x64/SHA256SUMS').read_text().splitlines()))
from recheck import analyse
sensitivity=obj('checks/recheck.json')
assert sensitivity['rows']==664
assert sensitivity['sha256_per_request']==[r['sha256'] for r in trace['stock']['requests'][:14]]
assert all(sensitivity[k]==v for k,v in analyse().items())
report=dict(sensitivity=sensitivity,kernels=kernels,precision=checks,dispatch=used,predictor=predict)
(o/'controle.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(checks,indent=2))
