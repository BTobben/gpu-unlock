"""Recompute rates from raw nanoseconds. Distinguish TG from context decode."""
from pathlib import Path
import csv, json, statistics as stats, sys, collections
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def rows(p):
    with (o/p).open() as f:return list(csv.DictReader(f))
def write(p,rr):
    if not rr:return
    with (o/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
def num(x):return round(x,4)
def statsrow(test,w,x):
    return dict(test=test,variant=w,n=len(x),median=num(stats.median(x)),minimum=num(min(x)),maximum=num(max(x)),aggregate=num(stats.harmonic_mean(x)))
results=[];by=collections.defaultdict(list)
for f in sorted((o/'bench').glob('*.json')):
    kind,i,w=f.stem.split('-')
    for r in json.loads(f.read_text()):
        assert r['build_number']==13525 and r['model_type']=='qwen2 7B Q4_0' and r['gpu_info'].endswith('GTX 1070')
        assert r['n_gpu_layers']==99 and r['n_depth']==0
        assert ('Vulkan' if w=='vulkan' or kind=='vk' else 'CUDA') in r['backends']
        n=r['n_gen'] or r['n_prompt']
        key=('pp' if r['n_prompt'] else 'tg')+str(n) if kind in ('short','steady') else kind
        by[key,w].extend(n*1e9/t for t in r['samples_ns'])
for (k,w),x in sorted(by.items()):results.append(statsrow(k,w,x))
for f in sorted((o/'context').glob('*.csv')):
    data=rows(f)
    assert [int(r['position']) for r in data]==[8192,8256,16384,16448]
    for depth in (8192,16384):
        x=[int(r['tokens'])*1e9/int(r['ns']) for r in data if int(r['depth'])==depth]
        results.append(statsrow(str(depth),f.stem,x))
write('rates.csv',results)
for r in results:print(r['test'],r['variant'],r['n'],r['median'],r['minimum'],r['maximum'])
control=rows('checks/cuda.csv')
checks=[]
def compare(test,w,a,b):
    assert len(a)==len(b) and all(x.get('target')==y.get('target') and x.get('position')==y.get('position') for x,y in zip(a,b))
    checks.append(dict(test=test,variant=w,positions=len(a),top1_equal=sum(x['top1']==y['top1'] for x,y in zip(a,b)),
      hash_equal=sum(x['logits_hash']==y['logits_hash'] for x,y in zip(a,b)),
      mean_abs_nll_diff=stats.mean(abs(float(x['nll'])-float(y['nll'])) for x,y in zip(a,b))))
for w in ('phase5','phase6','vulkan'):
    if (o/'checks'/(w+'.csv')).exists():compare('fixed',w,control,rows('checks/'+w+'.csv'))
for kv in ('f16','q8_0'):
    for w in ('phase6','vulkan'):
        ref=o/'context'/('cuda-'+kv+'.csv');alt=o/'context'/(w+'-'+kv+'.csv')
        if ref.exists() and alt.exists():compare(kv,w,rows(ref),rows(alt))
write('checks/comparison.csv',checks)
sensors=collections.defaultdict(list)
for r in rows('driver/sensors.csv'):sensors[r['run']].append(r)
states=[]
for r in rows('driver/conditions.csv'):
    assert r['mode_after']==r['mode_before']
    group=sensors[r['run']]
    high=[s for s in group if int(s['gpu_pct'])>=90]
    def med(k):return stats.median(float(s[k]) for s in high) if high else ''
    states.append(dict(run=r['run'],max_C=max(int(s['temp_C']) for s in group),min_free_MiB=min(int(s['free_MiB']) for s in group),
        busy_samples=len(high),pstates=' '.join(sorted(set(s['pstate'] for s in high))),median_sm_MHz=med('sm_MHz'),
        median_mem_MHz=med('mem_MHz'),median_power_W=med('power_W'),cap_us=r['cap_us'],thermal_us=r['thermal_us']))
write('driver/summary.csv',states)
