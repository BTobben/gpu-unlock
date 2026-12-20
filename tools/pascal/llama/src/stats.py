"""Generate compact diagnostics and checks from trace data. No GPU required."""
import csv,sys,json,statistics as st
from pathlib import Path
src=Path(__file__).resolve().parent
o=Path(sys.argv[1]) if len(sys.argv)>1 else src.parent
def rows(f):
    with f.open() as inp:return list(csv.DictReader(inp))
def med(rr,k):return st.median(float(r[k]) for r in rr)
def dump(f,data):
    with f.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
stream=rows(o/'stream/bandwidth.csv')
for op in ('read','copy'):
    v=[r for r in stream if r['operation']==op]
    assert len(v)==9
    print(op,med(v,'GBs'))
diagnostics=[]; sensors=[]
for k in ['7B-Q4','7B-Q5']:
    d=o/k
    if not (d/'profile.csv').exists():continue
    matrix=rows(d/'profile.csv')
    for v in ('stock','phase3','phase4'):
        rr=[r for r in matrix if r['version']==v]
        trace=rows(d/(v+'-trace.csv'))
        times=[sum(float(r['us']) for r in trace if int(r['token'])==i)/1000 for i in range(5,45)]
        assert all(t>0 for t in times)
        covered=[r for r in rr if r['mode']!='0']
        gate=next(r for r in rr if r['rows']=='18944')
        assert gate['calls_per_token']=='56' and sum(int(r['calls_per_token']) for r in rr)==197
        stats=dict(model=k,plan=v,custom_calls=sum(int(r['calls_per_token']) for r in covered),
               baseline_time_pct=round(sum(float(r['baseline_time_pct']) for r in covered),2),
               weights_GB=round(sum(float(r['weight_MB']) for r in rr)/1000,5),
               gate_up_p50_ms=gate['p50_ms'],gate_up_stock_time_pct=gate['baseline_time_pct'],
               all_mmvq_p50_ms=round(st.median(times),4))
        diagnostics.append(stats);print(stats)
    samples={}
    for r in rows(d/'sensors.csv'):
        if not r['run'].startswith('tg'):continue
        seq=samples.setdefault(r['run'],[])
        if seq and float(seq[-1]['sec'])>=float(r['sec']):seq.clear()
        seq.append(r)
    for tag,a in samples.items():
        busy=[x for x in a if float(x['power_W'])>=100]
        if not busy: continue
        sensors.append(dict(model=k,run=tag,start_C=a[0]['temp_C'],peak_C=max(int(x['temp_C']) for x in a),
            minimum_free_MiB=min(int(x['free_MiB']) for x in a),busy_samples=len(busy),median_sm_MHz=med(busy,'sm_MHz'),
            median_mem_MHz=med(busy,'mem_MHz'),mean_busy_W=round(st.mean(float(x['power_W']) for x in busy),2)))
dump(o/'diagnostics.csv',diagnostics)
dump(o/'conditions.csv',sensors)
