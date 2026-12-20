"""Offline cross-checks for the published phase-9 runs. No CUDA or GGUF files required."""
import csv,json,sys,hashlib,math,re
from pathlib import Path
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def data(name):
    with (o/name).open() as f:return list(csv.DictReader(f))
tasks=['prompt','koffie','trein','brief','stad']
ones='s00 p00 pd1 pl1 sd1 na3 nl3 nd1 sa3 sg3 ng1 sb3 sw3'.split()
three='ng3 nb3 nw3'.split()
keys={f'{task}-1-{name}' for task in tasks for name in ones}
keys.update(f'{task}-{i}-{name}' for task in tasks for name in three for i in [1,2,3])
keys.add('prompt-2-s00')
keys.update(f'{task}-1-{name}' for task in ('brood','markt','muziek') for name in ('p00','s00','nw3'))
paths={p.stem:p for p in (o/'raw').glob('*.json')}
assert set(paths)==keys,(keys-set(paths),set(paths)-keys)
rows=data('runs.csv')
assert len(rows)==len(keys)
cond=data('driver/conditions.csv')
assert all(r['mode_after']==r['mode_before']==r['mode_used'] for r in cond)
tags=[r['run'] for r in cond]
assert len(tags)==len(set(tags)) and keys.issubset(tags)
txt=(o/'checks/runtime.txt').read_text()
groups={k:s for k,s in zip(tags,re.split('^(?:'+'|'.join(map(re.escape,tags))+r')$',txt,flags=re.M)[1:])}
assert set(groups)==set(tags)
assert len(data('events.csv'))==864
assert len(data('kernels.csv'))==12
assert len(data('verification.csv'))==4
assert all(x['hash_matches']==x['n']=='36' for x in data('verification.csv'))
assert len(data('comparison.csv'))==len(ones)+len(three)
assert len(data("holdout.csv"))==3
for a in data('comparison.csv'):
    rr=[r for r in data('details.csv') if r['method']==a['method']]
    assert len(rr)==5
    assert abs(float(a['pooled'])-sum(int(float(x['tokens']))-1 for x in rr)/sum(float(x['gen_s']) for x in rr))<1e-5
mismatch=[]
for tag,p in paths.items():
    task,i,w=tag.split('-')
    d=json.loads(p.read_bytes().decode(errors='replace'));ids=d['ids']
    assert len(ids)==128==d['tokens'] and d['steps']+d['accepted']==127
    assert d['prompt_tokens']+d['tokens']<=256
    assert d['proposed']>=d['accepted'] and d['tokens']>0
    assert abs(127/d['generation_s']-d['tps'])<.00002
    assert abs(128/(d['prefill_s']+d['generation_s'])-d['total_tps'])<.00002
    assert d['verify_s']+d['draft_s']<=d['generation_s']+.00001
    if w.startswith('n'):
        assert 'P9 multi2=' in groups[tag]
        cols=[int(x) for x in re.search(r'P9 multi2=(\d+) multi3=(\d+) multi4=(\d+)',groups[tag]).groups()]
        assert cols==[n*141 for n in d['widths'][1:]],(tag,cols,d['widths'])
        ref=json.loads(paths[task+'-1-p00'].read_bytes().decode(errors='replace'))
        if ids!=ref['ids']:mismatch.append(tag)
    if w[1] in 'gbw':
        assert d['external']+d['local']==d['proposed'] and d['draft_calls']==0
    if w in three:
        assert ids==json.loads(paths[task+'-1-'+w].read_bytes().decode(errors='replace'))['ids']
print('Verified',len(paths),'responses,',len(tags),'monitored processes and 144 comparisons of logit hashes.')
print('Phase 9 outputs differing from phase 8 direct:',mismatch)
