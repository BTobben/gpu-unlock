from pathlib import Path
import csv,statistics as st,sys,collections
root=Path(sys.argv[1])
shapes=collections.defaultdict(lambda:collections.defaultdict(list))
for r in csv.DictReader((root/'tune.csv').open()):
    shapes[tuple(int(r[q]) for q in ['type','k','rows'])][int(r['mode'])].append(r)
assert len(shapes)==7,len(shapes)
with (root/'phase4.txt').open('w') as f,(root/'selection.csv').open('w') as g:
    w=csv.writer(g);w.writerow(['type','k','rows','mode','stock_us','candidate_us','all_bit_equal','median_gain_pct','wins','chosen'])
    for s,ms in shapes.items():
        median={m:st.median(float(r['us']) for r in rr) for m,rr in ms.items()}
        valid={m:all(int(r['bit_equal']) for r in rr) for m,rr in ms.items()}
        wins={m:sum(float(r['us'])<float(b['us']) for r,b in zip(rr,ms[0])) for m,rr in ms.items()}
        assert all(len(rr)==11 for rr in ms.values())
        eligible=[m for m in ms if m and valid[m] and median[m]<.975*median[0] and wins[m]>=7]
        best=min(eligible,key=median.get) if eligible else 0
        if best:print(*s,best,file=f)
        print(s,'mode',best, 'times',[(m,round(median[m],1),wins[m]) for m in sorted(ms) if valid[m]], 'excluded',[m for m in ms if not valid[m]])
        for m in sorted(ms):w.writerow([*s,m,median[0],median[m],int(valid[m]),round(100*(1-median[m]/median[0]),3),wins[m],int(m==best)])
