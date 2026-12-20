import os,csv,statistics as st,sys
from pathlib import Path
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ['O'])
data=list(csv.DictReader((o/'events.csv').open()))
assert len(data)==864
with (o/'profile.txt').open('w') as f,(o/'kernels.csv').open('w') as g:
    w=csv.writer(g);w.writerow(['columns','shape','old_us','candidate','new_us','wins','selected','delta_pct'])
    for n in range(2,5):
        row=[]
        for j in range(4):
            ts={}
            for m in range(5 if j==3 else 9):
                r=[x for x in data if (x['columns'],x['shape'],x['mode'])==(str(n),str(j),str(m))]
                assert len(r)==9
                if all(int(x['bit_equal']) for x in r):ts[m]=[float(x['us']) for x in r]
            a=st.median(ts[0]);best=min(ts,key=lambda m:st.median(ts[m]));b=st.median(ts[best])
            wins=sum(y<x for x,y in zip(ts[0],ts[best]))
            use=best if b<a*.985 and wins>=6 else 0
            row.append(use);w.writerow([n,j,a,best,b,wins,use,round(100*(st.median(ts[use])/a-1),2)])
        print(*row,file=f)
