"""Reproducible, time-weighted comparison by context depth."""
import json,os
from pathlib import Path
from labels import names
o=Path(os.environ['O'])
z=json.loads((o/'summary.json').read_text())
m=z['pooled']
keys=[k for k in ('stock','fase12','fase13-single','fase13-duo','fase13-joint','fase13-packed','fase13-reuse','fase13-index') if k in m]
fmt=lambda x:f'{x:.2f}'.replace('.',',')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="730" viewBox="0 0 1250 730" role="img" aria-labelledby="t"><title id="t">GTX 1070 • snelheid en antwoorden bij 8K en 16K</title><rect width="1250" height="730" fill="#fafbfa"/>']
def label(x,y,t,size=18,bold=400,c='#172e3b',anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>')
def line(x,y,x1,y1,color,dash='none'):
    s.append(f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
label(42,40,'GTX 1070    /    FASE 13    ·    QWEN2.5-7B-INSTRUCT    ·    Q4_0',16,700,'#346579')
label(42,88,'Hoeveel tijd bespaart de voorspeller?',35,700)
label(42,125,'Tokens per seconde bij vijf schrijfopdrachten. De score telt correcte antwoorden op de documentvragen.',19,400,'#465e6c')
for j,d in enumerate(['8192','16384']):
    x=272+j*485
    label(x,179,'8.192 tokens' if j==0 else '16.384 tokens',23,700)
    label(x+400,179,'Goed',17,700,'#465e6c','middle')
    for n in (0,25,50):
        xx=x+n*6.4
        line(xx,221,xx,579,'#ac5427' if n==50 else '#d7dfe1','5 4' if n==50 else 'none')
        label(xx,211,'Doel 50' if n==50 else str(n),15,600,'#ac5427' if n==50 else '#465e6c','middle')
    winner=max(keys,key=lambda k:m[k][d]['all']['tps'])
    for k,key in enumerate(keys):
        y=245+k*45
        a=m[key][d];v=a['all']['tps'];cnt=a['qa']['count']+a['extra']['count'];score=a['qa']['correct']+a['extra']['correct']
        c='#08755b' if key==winner else '#5c748e' if k<2 else '#306f87'
        if j==0:label(42,y+7,names[key],18,600 if key==winner else 400)
        end=x+v*6.4
        s.append(f'<rect x="{x}" y="{y-13}" width="{v*6.4:.2f}" height="26" rx="3" fill="{c}"/>')
        label(end-9,y+6,fmt(v),17,700,'#ffffff','end')
        label(x+400,y+7,f'{score}/{cnt}',19,700,'#324d60','middle')
line(42,602,1205,602,'#d7dfe1')
label(42,638,'Groen markeert de hoogste snelheid per contextlengte. De tijd om het document in te lezen is uitgesloten.',17)
label(42,670,'Bij 16K zijn drie extra vragen gesteld. De scores meten het terugvinden van feiten in één document.',17)
label(42,701,'Het 7B-model controleert alle voorstellen. De taalindex gebruikt geen extra neuraal model.',17)
s.append('</svg>')
(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')
