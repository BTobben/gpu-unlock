from pathlib import Path
import os,statistics as st,csv
o=Path(os.environ['O'])
data=list(csv.DictReader((o/'micro3.csv').open()))
plan=[]
longplan=(o/"phase7.txt").read_text().splitlines()
for q in ('f16','q8_0'):
    d=[x for x in data if x['cache']==q and int(x['length'])==256]
    assert len(d)==16*7 and max(float(x['max_abs']) for x in d)<2e-5
    times={m:st.median(float(x['us']) for x in d if int(x['mode'])==m) for m in range(1,17)}
    best=min(times,key=times.get)
    print(q,best,times)
    plan.append(' '.join([str(best),*longplan[len(plan)].split()[1:]]))
(o/'fast.txt').write_text('\n'.join(plan)+'\n')
