"""Integrity checks for the full, recorded phase 8 run. No GPU is required."""
import csv,json,sys,re,math
from pathlib import Path
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def data(p):
    with (o/p).open() as f:return list(csv.DictReader(f))
direct=data('generation.csv')
assert len(direct)==12 and all(int(x['n'])==(3 if x['test']=='series' else 6) for x in direct)
fixed=data('fixed.csv')
assert all(int(x['hashes'])==48 for x in fixed if x['reference']=='phase7' and x['variant'] not in ['cuda','phase7'])
assert len(data('head-us.csv'))==9 and all(r['all_equal']=='True' for r in data('head-us.csv'))
runs=data('spec-runs.csv')
assert len(runs)==59,len(runs)
conds=data('driver/conditions.csv')
assert len({r['run'] for r in conds})==len(conds)
tags=[r['run'] for r in conds]
text=(o/'checks/runtime.txt').read_text()
groups={k:s for k,s in zip(tags,re.split('^(?:'+'|'.join(map(re.escape,tags))+r')$',text,flags=re.M)[1:])}
assert set(groups)==set(tags)
for i in [1,2,3]:
    s=groups[f'series-{i}-phase8']
    assert 'gates=9016 bias=35742 heads=322 multi=0' in s
for r in runs:
    task,i,w=r['task'],r['run'],r['method'];key=f'{task}-{i}-{w}'
    obj=json.loads((o/'spec'/(key+'.json')).read_text())
    assert len(obj['ids'])==128==obj['tokens']
    assert obj['accepted']<=obj['proposed']<=obj['steps']*obj['k']
    assert obj['prompt_tokens']+obj['tokens']<=1024
    if w.startswith('f'):
        assert re.search(r'P8 .*multi=[1-9]',groups[key]),key
        assert groups[key].count('P6 pack ')==2 and groups[key].count('P6 restore ')==1
    if w=='p8' or w.startswith('f'):assert int(r['same_p8'])==1,key
assert all(x['mode_before']==x['mode_after'] for x in conds)
assert all(int(x['thermal_us'])==0 for x in conds)
print('Verified',len(conds),'monitored processes,',len(runs),'greedy runs,',len(data('samples.csv')),'benchmark samples.')
