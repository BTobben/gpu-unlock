"""Summarize observed temperatures and clocks of the retained runs only."""
from pathlib import Path
import csv,sys,json,statistics as st
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
out=[]
for file in sorted(o.rglob('sensors.csv')):
    d=file.parent
    blocks={}
    for r in csv.DictReader(file.open()):
        key=r['run']
        if not key[0].isdigit():continue
        seq=blocks.setdefault(key,[[]])
        if seq[-1] and float(r['sec'])<float(seq[-1][-1]['sec']):seq.append([])
        seq[-1].append(r)
    for tag,attempts in blocks.items():
        p=d/(tag+'.json')
        if not p.exists():continue
        try: pp,tg=json.loads(p.read_text())
        except (json.JSONDecodeError,ValueError):continue
        rows=attempts[-1]
        hot=[r for r in rows if float(r['util_pct'])>=50]
        result=dict(series=str(d.relative_to(o)),tag=tag,utc=pp['test_time'],retained_samples=len(rows),
                    retries=len(attempts)-1,start_C=rows[0]['temp_C'],
                    max_C=max(int(r['temp_C']) for r in rows),busy_samples=len(hot),
                    busy_median_sm_MHz=st.median(int(r['sm_MHz']) for r in hot) if hot else '',
                    busy_median_mem_MHz=st.median(int(r['mem_MHz']) for r in hot) if hot else '',
                    min_free_MiB=min(int(r['free_MiB']) for r in rows),tg64=tg['avg_ts'])
        out.append(result)
with (o/'temperaturen.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(sorted(out,key=lambda r:r['utc']))
for series in sorted(set(r['series'] for r in out)):
    rows=[r for r in out if r['series']==series]
    temp=[r['max_C'] for r in rows]
    print(series,len(rows),min(temp),max(temp),sum(r['retries'] for r in rows))
