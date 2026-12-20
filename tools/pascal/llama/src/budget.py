"""Estimate one token's weight traffic and kernel time from measured data."""
import csv,sys,json,statistics as st
from pathlib import Path
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def data(file):return list(csv.DictReader((o/file).open()))
w=json.loads((o/'weights.json').read_text())['bytes_by_ggml_type']
sizes={(3584,3584):56,(3584,512):56,(3584,18944):56,(18944,3584):28,(3584,152064):1}
b=sum(int(w[k]) for k in ('2','14'))
assert sum(k*n*c*18//32 for (k,n),c in sizes.items() if n!=152064)==w['2']
assert 3584*152064*210//256==w['14']
sel=[x for x in data('selection.csv') if x['selected']=='1']
assert len(sel)==5
us=sum(sizes[int(r['k']),int(r['rows'])]*float(r['packed_us']) for r in sel)
bw=st.median(float(r['GBs']) for r in data('driver/bandwidth.csv') if r['operation']=='read')
tg=next(float(r['median']) for r in data('rates.csv') if r['test']=='tg64' and r['variant']=='phase6')
out=dict(bytes_per_token_Q4_0_Q6_K=b,read_GBs=bw,weight_GBs_tg64=tg*b/1e9,weight_GBs_target=50*b/1e9,
         target_pct_read=100*50*b/1e9/bw,token_ms=1000/tg,target_ms=20,isolated_matrix_sum_ms=us/1000,
         difference_ms=1000/tg-us/1000)
print(out)
(o/'driver/budget.json').write_text(json.dumps(out,indent=2)+'\n')
