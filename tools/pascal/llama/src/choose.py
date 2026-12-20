from pathlib import Path
import csv,statistics,sys
d=Path(sys.argv[1])
data=list(csv.DictReader((d/'tune.csv').open()))
assert data
shapes={}
for r in data:
    key=tuple(int(r[k]) for k in ('type','k','rows'))
    shapes.setdefault(key,[[],[],[]])[int(r['mode'])].append(r)
with (d/'plan.txt').open('w') as f, (d/'selection.csv').open('w') as s:
    out=csv.writer(s)
    out.writerow(['type','k','rows','example','stock_us','one_us','two_us','bit_equal_1','bit_equal_2','choice'])
    for key,allrows in shapes.items():
        assert all(len(rr)==9 for rr in allrows)
        t=[statistics.median(float(r['us']) for r in rr) for rr in allrows]
        same=[all(int(r['bit_equal']) for r in rr) for rr in allrows]
        choices=[i for i in [1,2] if same[i] and t[i]<.98*t[0]]
        choice=min(choices,key=t.__getitem__) if choices else 0
        print(key,[round(x,2) for x in t],same,choice)
        out.writerow([*key,allrows[0][0]['name'],*t,*same[1:],choice])
        if choice: print(*key,choice,file=f)
