"""Plot the context rates from raw time totals, using the same scale throughout."""
from pathlib import Path
import csv,sys,html
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
rows={(x['test'],x['cache']):x for x in csv.DictReader((o/'rates.csv').open())}
b=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="760" viewBox="0 0 1060 760">']
fg='#142E43';muted='#415F73'
def rect(x,y,w,h,fill,r=3):
    b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def label(x,y,t,z=17,c=fg,w=400,a='start'):
    b.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{z}" fill="{c}" font-weight="{w}" text-anchor="{a}">{html.escape(t)}</text>')
def line(x,y,xx,yy,c):
    b.append(f'<path d="M{x},{y} L{xx},{yy}" stroke="{c}"/>')
rect(0,0,1060,760,'#F1F5F7',0)
label(43,43,'GTX 1070   /   FASE 7   /   QWEN2.5-7B-INSTRUCT   /   Q4_0',16,muted,700)
label(41,94,'Sneller genereren met een gevulde context',36,fg,700)
label(43,131,'Tokens per seconde na 8.192 en 16.384 invoertokens',21,muted)
rect(32,156,996,512,'#FFFFFF',14)
legend=[('cuda','CUDA','#8799B1'),('phase6','CUDA fase 6','#405F85'),('phase7','CUDA fase 7','#00806C')]
for i,(_,t,c) in enumerate(legend):
    x=[58,205,407][i];rect(x,181,20,16,c);label(x+29,196,t,17,fg,600)
label(942,196,'T.o.v. fase 6',16,muted,600,'middle')
x0=210;s=12.8
for tick in range(0,51,10):
    x=x0+s*tick
    line(x,239,x,639,'#D6E3E9')
    label(x,227,str(tick),15,muted,500,'middle')
for j,(d,c) in enumerate([(8192,'f16'),(8192,'q8_0'),(16384,'f16'),(16384,'q8_0')]):
    y=246+100*j
    r=rows['depth'+str(d),c]
    label(58,y+45,str(d//1024)+'K · '+c.upper(),18,fg,700)
    for i,(w,_,color) in enumerate(legend):
        v=float(r[w]);rect(x0,y+26*i,v*s,19,color)
        label(x0+s*v+9,y+16+26*i,f'{v:.2f}'.replace('.',','),16,fg,600)
    delta=float(r['pct_vs_phase6'])
    label(942,y+46,f'{delta:+.1f}%'.replace('.',','),23,'#00705E',700,'middle')
    if j<3:line(53,y+85,1004,y+85,'#DEE8EC')
label(43,708,'Per combinatie is de totale tijd van twee opeenvolgende blokken van 64 tokens gemeten.',17,muted)
label(43,738,'F16 en Q8_0 zijn de formaten van de KV-cache. De modelgewichten blijven gelijk.',17,muted)
(o/'Vergelijking.svg').write_text('\n'.join(b+['</svg>']))
