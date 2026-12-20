"""Explain the short-context timing and compare output tokens on the same small input."""
from pathlib import Path
import csv,statistics as st,sys,json
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
metrics={r['model']:r for r in rows(o/'models.csv')}
base=o/'7B-Q8/stock-quality.csv'
q8=rows(base) if base.exists() else None
with (o/'diagnostics.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['model','phase4_ms_token','phase5_ms_token','saved_ms_token','median_pack_ms','estimated_tokens_to_pay_for_one_pack','Q8_0_top1_matches_48','full_gpu_effective_weight_GBs','mean_active_clock_MHz'])
 for r in rows(o/'results.csv'):
    if r['test']!='tg64':continue
    k=r['model'];d=o/k;row=metrics[k]
    old=1000/float(r['phase4']);new=1000/float(r['phase5'])
    cost=float(row['median_pack_ms']);delta=old-new
    hits=''
    if q8 and k.startswith('7B-'):
        data=rows(d/'stock-quality.csv')
        if [x['target'] for x in q8]==[x['target'] for x in data]:
            hits=sum(x['top1']==y['top1'] for x,y in zip(q8,data))
    bw=''
    if (d/'weights.json').exists() and len(set(row['gpu_layers'].split('/')))==1:
        weights=json.loads((d/'weights.json').read_text())
        bw=round(sum(n for i,n in weights['bytes_by_ggml_type'].items() if int(i)>1)/1e9*float(r['phase5']),2)
    sample=[int(x['sm_MHz']) for x in rows(d/'sensors.csv') if x['run'].startswith('tg64-') and x['run'].endswith('-phase5') and float(x['power_W'])>100]
    w.writerow([k,round(old,4),round(new,4),round(delta,4),cost,round(cost/delta,1) if delta>0 else '',hits,bw,round(st.mean(sample),1) if sample else ''])
