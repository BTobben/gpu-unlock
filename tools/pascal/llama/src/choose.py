import os,csv,statistics as st,sys,collections
from pathlib import Path
for k in sys.argv[1:]:
 d=Path(os.environ['O'])/k
 r=collections.defaultdict(lambda: collections.defaultdict(list))
 for x in csv.DictReader((d/'tune.csv').open()):r[tuple(int(x[y]) for y in ('type','k','rows'))][int(x['mode'])].append(x)
 assert r
 with (d/'phase6.txt').open('w') as f,(d/'selection.csv').open('w') as g:
  w=csv.writer(g);w.writerow(['type','k','rows','mode','base_us','packed_us','wins','bit_equal','selected'])
  for dims,by in r.items():
   assert all(len(rr)==11 for rr in by.values())
   med={m:st.median(float(x['us']) for x in rr) for m,rr in by.items()}
   ok={m:all(int(x['bit_equal']) for x in rr) for m,rr in by.items()}
   wins={m:sum(float(x['us'])<float(y['us']) for x,y in zip(rr,by[0])) for m,rr in by.items()}
   best=min([m for m in by if ok[m] and wins[m]>=7 and med[m]<med[0]*.985] or [0],key=med.get)
   print(k,dims,best,round(med[0],2),round(med[best],2),round(100*(1-med[best]/med[0]),2),sum(ok.values()))
   if best:print(*dims,best,file=f)
   for m in by:w.writerow([*dims,m,med[0],med[m],wins[m],int(ok[m]),int(best==m)])
