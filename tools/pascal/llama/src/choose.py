from pathlib import Path
import os,sys,statistics as st,csv
o=Path(os.environ['O'])
source=o/'micro2.csv'
if not source.exists():source=o/'micro3.csv'
rows=[x for x in csv.DictReader(source.open()) if int(x['mode'])<=12]
sel={}
with (o/'selection.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['cache','length','mode','median_us','max_abs','chosen'])
    for q in ('f16','q8_0'):
        for n in (256,8448,16640):
            r=[x for x in rows if x['cache']==q and int(x['length'])==n]
            assert len(r)==12*7
            times={m:st.median(float(x['us']) for x in r if int(x['mode'])==m) for m in range(1,13)}
            errors={m:max(float(x['max_abs']) for x in r if int(x['mode'])==m) for m in times}
            assert max(errors.values())<2e-5
            best=min(times,key=times.get);sel[q,n]=best
            print(q,n,best,times[best],max(errors.values()))
            for m,t in times.items():w.writerow([q,n,m,t,errors[m],int(m==best)])
with (o/'phase7.txt').open('w') as f:
    for q in ('f16','q8_0'):
        print(*(sel[q,n] for n in (256,8448,16640)),file=f)
