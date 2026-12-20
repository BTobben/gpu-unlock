"""Verify the separate one-matrix fallback control without adding timing samples."""
import csv, json, os, re
from pathlib import Path
if not __debug__:raise SystemExit('Run Python without optimization')
root=Path(os.environ['O'])
o=root/'control'
tag='q4-p30-chat-mix'
log=(o/'checks/runtime.txt').read_text()
assert log.count('P30 fallback ')==1
assert 'P30 fallback blk.31.attn_q.weight bytes=11796480' in log
assert 'P20 calls q4=5950 q6=68 q8=0 copies=173 bytes=2320435200 skips=1' in log
assert 'P30 snapshots=4 complete=4' in log
assert 'offloaded 33/33 layers to GPU' in log
packed,=re.findall(r'P29 packed=(\d+) four=(\d+) checked=(\d+) floats=(\d+)',log)
assert list(map(int,packed))==[2320435200,5344,5344,133820928-8192*129],packed
def load(p):
    return json.loads((o/p).read_text())
for name in [tag+'.requests',tag+'.trace.json','states-mix.json']:
    assert (o/'checks'/name).read_bytes()==(root/'checks'/name).read_bytes()
trace=load('checks/'+tag+'.trace.json')
assert trace['identical'] and trace['rows']==trace['equal_rows']==800
assert trace['scores']==198656000 and trace['finite']
states=load('checks/states-mix.json')
assert len(states)==4 and all(s['identical'] and s['sha256']==s['candidate'] for s in states)
def read(d):
    return list(map(json.loads,(d/'raw'/(tag+'.jsonl')).read_text().splitlines()))
for r,b in zip(read(root),read(o),strict=True):
    assert all(r[k]==b[k] for k in ('limit','name','prompt_digest','text','usage','stop','depth'))
conditions,=csv.DictReader((o/'driver/conditions.csv').open())
assert conditions['run']==tag and conditions['mode_before']==conditions['mode_used']==conditions['mode_after']
samples=list(csv.DictReader((o/'driver/sensors.csv').open()))
assert all(s['run']==tag and int(s['temp_C'])<81 and int(s['free_MiB'])>=140 for s in samples)
assert float(samples[0]['s'])<1 and 0<=float(conditions['wall_s'])-float(samples[-1]['s'])<3
assert all(0<float(b['s'])-float(a['s'])<=2 for a,b in zip(samples,samples[1:]))
print('Fallback audit passed:',trace['scores'],'bit-identical scores and',len(states),'matching checkpoints')
