"""Reconcile prompt digests, traces, reversible layouts and actual test binaries."""
import os,json,re,csv,hashlib,statistics
from pathlib import Path
o=Path(os.environ['O'])
def obj(name):return json.loads((o/name).read_text())
summary=obj('summary.json')
runs=summary['pooled']
tags=['stock','strict','q4only','fase12','fase13','micro']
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
assert all(checks[k]['equal_logits'] and checks[k]['equal_texts']==10 and checks[k]['equal_short']==17 for k in ('strict','q4only','micro'))
assert all(v.get('kv','f16')=='f16' and not v['timings'].get('draft_n',0) for k in ('strict','q4only') for v in raw[k])
for name in ['stock','strict','q4only','micro']:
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
assert re.search(r'P14 q4=[1-9]\d*,0,0 q6=[1-9]\d* split_attention=0',runtime)
assert re.search(r'P14 q4=[1-9]\d*,0,0 q6=0 split_attention=0',runtime)
assert re.search(r'P14 micro=1 proposed=[1-9]',runtime)
assert re.search(r'P14 q4=[1-9]\d*,[1-9]\d*,\d+ q6=[1-9]\d* split_attention=[1-9]',runtime)
assert (o/'checks/micro.txt').read_text().split()==['1048576','7838eb832916f555954e6190ab30503c1d2327f60a71bbb1907183889a7ce1b7']
for f in ['api','api-q4']:
    api=obj('checks/'+f+'.json')
    assert api['stream_equal'] and api['missing_key']==401 and api['temperature_06_no_draft']
assert obj('checks/api.json')['chat']==obj('checks/api-q4.json')['chat']
cond=list(csv.DictReader((o/'driver/conditions.csv').open()))
assert {row['run'] for row in cond}==set(tags+['api','api-q4','matrix'])
assert all(r['mode_after']==r['mode_before']==r['mode_used'] for r in cond)
for row in summary['telemetry'].values():assert row['max_temp']<81 and row['min_free']>=140
assert all(hashlib.sha256((o/'linux-x64'/f).read_bytes()).hexdigest()==h for h,f in (s.split() for s in (o/'linux-x64/SHA256SUMS').read_text().splitlines()))
report=dict(precision=checks,matrices=items,restored_bytes=sum(restored.values()),matrix_values=sum(x['bit_equal'] for x in items),
    median_matrix_factor={n:statistics.median(i['speedup'] for i in items if i['columns']==n) for n in [1,2,3]})
(o/'controle.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(checks,indent=2))
