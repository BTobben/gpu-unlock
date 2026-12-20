"""Static figure for the measured 7B throughput, on a shared zero-based scale."""
import json,os
from pathlib import Path
o=Path(os.environ['O'])
z=json.loads((o/'summary.json').read_text())
m={(a['run'],a['depth']):a for a in z['metrics']}
names=['stock-longonly','fase10-longonly','fase11-matched-longonly']
colors=['#708296','#29678c','#007868']
def fmt(x):return f'{x:.2f}'.replace('.',',')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="624" viewBox="0 0 1080 624" role="img" aria-labelledby="t"><title id="t">Generatiesnelheid van drie servers op de GTX 1070</title><rect width="1080" height="624" fill="#fafbfa"/>']
def label(x,y,t,size=18,bold=400,c='#172e3b',anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>')
label(42,43,'GTX 1070     /     FASE 11   ·   QWEN2.5-7B     ·     Q4_0     ·     F16 KV',16,700,'#346579')
label(42,92,'Generatiesnelheid bij een gevulde context',34,700)
x0=280
for n in range(0,51,10):
    x=x0+n*14
    s.append(f'<path d="M{x} 151V527" stroke="{("#ac5427" if n==50 else "#d7dfe1")}" stroke-width="1.5" stroke-dasharray="{("6 4" if n==50 else "none")}"/>')
    label(x,139,'Doel 50' if n==50 else str(n),16,600,'#ac5427' if n==50 else '#465e6c','middle')
label(43,139,'Tokens per seconde',16,600,'#465e6c')
for j,d in enumerate([8192,16384]):
    y=179+j*194
    label(42,y+55,'8K' if not j else '16K',25,700)
    for k,key in enumerate(names):
        yy=y+k*46
        v=m[key,d]['tps']
        label(254,yy+8,['llama.cpp','Fase 10','Fase 11'][k],19,700 if k==2 else 400,anchor='end')
        s.append(f'<rect x="{x0}" y="{yy-15}" width="{14*v:.2f}" height="31" rx="3" fill="{colors[k]}"/>')
        label(x0+14*v+12,yy+7,fmt(v),19,700,colors[k])
s.append('<path d="M42 320H1024" fill="none" stroke="#d7dfe1"/>')
label(42,566,'Per combinatie drie Nederlandse antwoorden van 128 tokens. Eerste token en prompttijd uitgesloten.',16)
label(42,594,'Eén gebruiker, volledige context, dezelfde vragen en dezelfde volgorde voor alle drie de servers.',16,400,'#465e6c')
s.append('</svg>')
(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')
