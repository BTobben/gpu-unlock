"""First minute of the separate NVML trace from the Resources check."""
from pathlib import Path
import csv,sys,json
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
a=[r for r in csv.DictReader((o/'resources.csv').open()) if float(r['elapsed'])<=60]
g=['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="528" viewBox="0 0 1030 528"><rect width="100%" height="100%" rx="14" fill="#fafcfc"/>']
def label(x,y,l,size=15,c='#294c59',w=400,anchor='start'):
    g.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-weight="{w}" font-size="{size}" fill="{c}">{l}</text>')
def line(x,y,z,t,c):
    g.append(f'<line x1="{x}" x2="{z}" y1="{y}" y2="{t}" stroke="{c}"/>')
def X(t):return 90+15*float(t)
label(40,44,'GTX 1070   /   Wat veroorzaakt de pieken?',26,'#163746',700)
label(41,74,'Qwen2.5 7B Q4_K_M   ·   Eén minuut vanaf 23.27.01 uur   ·   NVML, circa vijf uitlezingen per seconde',16)
for start,end,title in [(5.11,10.6,'128'),(14.04,18.5,'128'),(36.13,47.09,'384 tokens'),(49.53,54.81,'128')]:
    label(X((start+end)/2),113,title,15,'#007662',700,'middle')
    line(X(start),120,X(end),120,'#007662')
label(X(27.5),113,'Afkoelen',15,'#526976',400,'middle')
for i in range(0,61,10):
    line(X(i),130,X(i),423,'#d7e3e5');label(X(i),448,f'{i} s',14,'#496773',400,'middle')
for key,div,y,units,c in [('gpu_pct',1,260,100,'#007663'),('used_MiB',1024,423,6,'#6653a0')]:
    for j in [0,.5,1]:
        yy=y-130*j;line(90,yy,990,yy,'#d7e3e5')
        label(78,yy+5,str(int(j*units))+(' %' if div==1 else ' GiB'),14,c,400,'end')
    pts=' '.join('%.1f,%.1f'%(X(t['elapsed']),y-130*float(t[key])/div/units) for t in a)
    g.append(f'<polygon points="90,{y} {pts} {X(a[-1]["elapsed"])},{y}" fill="{c}" fill-opacity=".09"/><polyline fill="none" points="{pts}" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/>')
label(42,486,'GPU-belasting',16,'#007663',700);label(208,486,'Bezet VRAM',16,'#6653a0',700)
label(42,511,'De lange run haalde 40,35 tokens/s. Tijdens de stabiele fase bleef de belasting 98–99% bij 5,43–5,45 GiB.',15)
g.append('</svg>')
(o/'GPU-belasting.svg').write_text(''.join(g)+'\n')
