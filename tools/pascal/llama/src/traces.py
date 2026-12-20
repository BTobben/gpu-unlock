import os,csv,statistics as st,collections as co,sys
from pathlib import Path
out=Path(sys.argv[1])
def read(v):
    data=list(csv.DictReader((out/(v+'-trace.csv')).open()))
    assert len(data)==40*197
    groups=co.defaultdict(list)
    for r in data:
        g=(r['type'],r['k'],r['rows'])
        groups[g].append(r)
    return groups
base=read('stock')
shapes=sorted(base,key=lambda k:-sum(int(r['bytes']) for r in base[k]))
def series(rr):
    times=co.defaultdict(float)
    for r in rr: times[int(r['token'])]+=float(r['us'])/1000
    assert len(times)==40
    return list(times.values())
total=sum(int(r['bytes']) for rr in base.values() for r in rr)/40
timesum=sum(st.median(series(rr)) for rr in base.values())
print('stock weight GB / sum medians ms',total/1e9,timesum)
lines=[]
for v in ('stock','phase3','phase4'):
    if not (out/(v+'-trace.csv')).exists():continue
    matrix=read(v)
    med=st.median(series(sum(matrix.values(),[])))
    print(v,'p50 ms per token',round(med,3))
    selected=0
    for g in shapes:
        rr=matrix[g];bs=sum(int(r['bytes']) for r in rr)/40
        assert len(set(r['mode'] for r in rr))==1
        mode=int(rr[0]['mode'])
        shares=st.median(series(base[g]))/timesum*100
        if mode:selected+=shares
        ms=st.median(series(rr))
        lines.append([v,*g,len(rr)//40,mode,round(bs/1e6,3),round(bs/total*100,2),round(shares,2),round(ms,4),round(bs/ms/1e6,2)])
        if v!='phase3':print(lines[-1])
    print('covered % of stock MMVQ time',round(selected,2))
with (out/'profile.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['version','type','k','rows','calls_per_token','mode','weight_MB','weight_pct','baseline_time_pct','p50_ms','effective_weight_GBs']);w.writerows(lines)
