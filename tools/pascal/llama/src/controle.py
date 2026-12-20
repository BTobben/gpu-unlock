"""Reconcile prompt digests, traces, reversible layouts and actual test binaries."""
import os,json,re,csv,hashlib,statistics
from pathlib import Path
o=Path(os.environ['O'])
def obj(name):return json.loads((o/name).read_text())
summary=obj('summary.json')
runs=summary['pooled']
tags=['stock','q4only','shared','attention','combined']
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
assert all(v.get('kv','f16')=='f16' and not v['timings'].get('draft_n',0) for k in ('stock','q4only','attention') for v in raw[k])
for name in tags:
    assert all(v.get('kv','f16')=='f16' for v in raw[name])
lines=(o/'checks/matrix.txt').read_text().splitlines()[1:]
shapes={(3584,3584),(3584,512),(3584,18944),(18944,3584),(3584,152064)}
items=[];restored={}
for line in lines:
    a=line.split()
    if a[0]=='restored':
        k,r,n=map(int,a[1:]);restored[(k,r)]=n;continue
    k,r,n,size=map(int,a[:4]);u,v=map(float,a[4:6]);matches=int(a[6])
    assert matches==r*n and u>0 and v>0
    items.append(dict(k=k,rows=r,columns=n,bytes=size,serial_us=u,packed_us=v,speedup=u/v,bit_equal=matches))
assert len(items)==15 and {(z['k'],z['rows'],z['columns']) for z in items}=={(k,r,n) for k,r in shapes for n in (1,2,3)}
assert set(restored)==shapes
for a in items:assert a['bytes']==restored[(a['k'],a['rows'])]
multiplicity={(3584,3584):56,(3584,512):56,(3584,18944):56,(18944,3584):28,(3584,152064):1}
assert sum(restored[shape]*multiplicity[shape] for shape in shapes)==obj('checks/traffic.json')['weight_bytes']
runtime=(o/'checks/runtime.txt').read_text()
assert re.search(r'P14 q4=[1-9]\d*,0,0 q6=0 split_attention=0',runtime)
assert re.search(r'P15 micro=1 proposed=[1-9]',runtime)
used={}
for tag in ['shared','attention','combined']:
    section=runtime.split('\n'+tag+'\n',1)[1]
    result=re.search(r'P15 q4=(\d+),(\d+),(\d+) shared_head=(\d+) split=(\d+) grouped=(\d+),(\d+),(\d+)',section)
    assert result
    a,b,c,h,f,x,y,z=map(int,result.groups())
    assert a and (b>0)==(h>0)==(tag!='attention') and (x>0)==(tag!='shared') and (y>0)==(tag=='combined')
    used[tag]=dict(q4_calls=[a,b,c],head_calls=h,split_calls=f,grouped_attention_calls=[x,y,z])
attention=[]
for row in (o/'checks/attention.txt').read_text().splitlines()[1:]:
    L,n,mode,bad,err,us=row.split()
    assert int(bad)==0 and float(err)==0 and float(us)>0
    attention.append(dict(length=int(L),columns=int(n),mode=int(mode),us=float(us)))
assert len(attention)==120 and {(i['length'],i['columns'],i['mode']) for i in attention}=={(l,n,m) for l in [8192,8448,12544,16384,16640] for n in (1,2,3) for m in range(-1,7)}
assert (o/'checks/micro.txt').read_text().split()==['1048576','7838eb832916f555954e6190ab30503c1d2327f60a71bbb1907183889a7ce1b7']
for f in ['api','api-combined']:
    api=obj('checks/'+f+'.json')
    assert api['stream_equal'] and api['missing_key']==401 and api['temperature_06_no_draft']
assert obj('checks/api.json')['chat']==obj('checks/api-combined.json')['chat']
cond=list(csv.DictReader((o/'driver/conditions.csv').open()))
assert {row['run'] for row in cond}.difference(['probe','probe2'])==set(tags+['api','api-combined','matrix','probe15'])
assert obj('checks/api.json')['draft']==0 and obj('checks/api-combined.json')['draft']>0
assert all(r['mode_after']==r['mode_before']==r['mode_used'] for r in cond)
for row in summary['telemetry'].values():assert row['max_temp']<81 and row['min_free']>=140
assert all(hashlib.sha256((o/'linux-x64'/f).read_bytes()).hexdigest()==h for h,f in (s.split() for s in (o/'linux-x64/SHA256SUMS').read_text().splitlines()))
report=dict(precision=checks,attention=attention,dispatch=used,matrices=items,checked_weight_bytes=sum(restored.values()),matrix_values=sum(x['bit_equal'] for x in items),
    median_matrix_factor={n:statistics.median(i['speedup'] for i in items if i['columns']==n) for n in [1,2,3]})
(o/'controle.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(checks,indent=2))
