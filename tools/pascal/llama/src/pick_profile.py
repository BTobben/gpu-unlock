"""Generate a candidate profile. Do not select timings with errors or a marginal benefit."""
import sys,os
from pathlib import Path
from collections import defaultdict
base=Path(os.environ['O'])
group=defaultdict(list)
for name in sys.argv[1:]:
    for row in (base/'checks'/name).read_text().splitlines()[1:]:
        q,d,n,m,l,e,a,b=row.split()
        group[q,int(d),int(n)].append((float(b)/float(a),int(m),int(e)))
lines=[]
for q in ['f16','q8_0']:
    for d in [8192,16384]:
        line=[]
        for n in range(1,5):
            options=group[q,d,n]
            best=min([(r,m) for r,m,e in options if not e]+[(.98,0)])
            line.append(str(best[1]))
            print(q,d,n,best[1],round(best[0],3),*[f'{m}={r:.2f}' for r,m,e in options if m>=6])
        lines.append(' '.join(line))
(base/'candidate.txt').write_text('\n'.join(lines)+'\n')
