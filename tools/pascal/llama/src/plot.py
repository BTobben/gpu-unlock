"""Reproducible, time-weighted comparison by context depth."""
import json,os
from pathlib import Path
from labels import names
o=Path(os.environ['O'])
z=json.loads((o/'summary.json').read_text())
m=z['pooled']
keys=[k for k in names if k in m]
fmt=lambda x:f'{x:.2f}'.replace('.',',')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="730" viewBox="0 0 1250 730" role="img" aria-labelledby="t"><title id="t">GTX 1070 • snelheid en tokens per stap bij 8K en 16K</title><rect width="1250" height="730" fill="#fafbfa"/>']
def label(x,y,t,size=18,bold=400,c='#172e3b',anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>')
def line(x,y,x1,y1,color,dash='none'):
    s.append(f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
label(42,40,'GTX 1070    /    FASE 18    ·    QWEN2.5-7B-INSTRUCT    ·    Q4_0',16,700,'#346579')
label(42,88,'Wat winnen we met de matrices en de voorspeller?',35,700)
label(42,125,'Tokens per seconde bij vijf schrijfopdrachten. Rechts staat het aantal uitvoertokens per 7B-stap.',19,400,'#465e6c')
for j,d in enumerate(['8192','16384']):
    x=272+j*485
    label(x,179,'8.192 tokens' if j==0 else '16.384 tokens',23,700)
    label(x+400,179,'Per stap',17,700,'#465e6c','middle')
    for n in (0,25,50):
        xx=x+n*6.4
        line(xx,221,xx,579,'#ac5427' if n==50 else '#d7dfe1','5 4' if n==50 else 'none')
        label(xx,211,'Doel 50' if n==50 else str(n),15,600,'#ac5427' if n==50 else '#465e6c','middle')
    winner=max(keys,key=lambda k:m[k][d]['all']['tps'])
    for k,key in enumerate(keys):
        y=246+k*51
        a=m[key][d];v=a['all']['tps']
        c='#08755b' if key==winner else '#5c748e' if key=='stock' else '#3a7489'
        if j==0:label(42,y+7,names[key],18,600 if key==winner else 400)
        end=x+v*6.4
        s.append(f'<rect x="{x}" y="{y-13}" width="{v*6.4:.2f}" height="26" rx="3" fill="{c}"/>')
        label(end-9,y+6,fmt(v),17,700,'#ffffff','end')
        label(x+400,y+7,fmt(a['all']['tokens_per_step']),19,700,'#324d60','middle')
line(42,602,1205,602,'#d7dfe1')
label(42,638,'Groen markeert de snelste meting. Alle geteste servers gaven bitgelijke scores ten opzichte van llama.cpp.',17)
label(42,670,'Eén stap levert één basistoken plus de geaccepteerde voorstellen. De tijd van de voorspeller telt mee.',17)
label(42,701,'De snelheid omvat het vastleggen van scores en sluit het inlezen van de prompt uit.',17)
s.append('</svg>')
(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')

# Convert to a common denominator. At 50 t/s each emitted token costs 20 ms.
control=json.loads((o/'controle.json').read_text())
s=[s[0].replace('snelheid en tokens per stap','tijd per uitgegeven token')]
label(42,40,'GTX 1070    /    FASE 18    ·    QWEN2.5-7B-INSTRUCT    ·    Q4_0',16,700,'#346579')
label(42,88,'Hoeveel tijd kost één uitvoertoken?',35,700)
label(42,124,'De stippellijn markeert 20 ms per token, het budget voor 50 tokens per seconde. Korter is sneller.',19,400,'#465e6c')
def rect(x,y,w,h,c):
    s.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')
blue='#285a71';green='#1a8775';goal='#b44721'
for x,c,title in [(42,blue,'7B-model en overige verwerking'),(436,green,'Voorspeller')]:
    rect(x,149,18,18,c)
    label(x+29,164,title,17,600)
for j,d in enumerate(['8192','16384']):
    x=272+j*485
    label(x,211,'8.192 tokens' if j==0 else '16.384 tokens',23,700)
    for n in (0,10,20,30,40,50):
        xx=x+n*7.45
        if n!=20:line(xx,255,xx,579,'#d7dfe1')
        label(xx,242,str(n),15,600,goal if n==20 else '#465e6c','middle')
    for k,key in enumerate(keys):
        y=277+46*k
        a=m[key][d]['all']
        draft=control['predictor'][key][d]['draft_ms']/a['tokens'] if key!='stock' else 0
        total=a['ms']/a['tokens']
        rest=total-draft
        rect(x,y-13,rest*7.45,26,blue)
        rect(x+rest*7.45,y-13,draft*7.45,26,green)
        if j==0:label(42,y+6,names[key],18)
        label(x+total*7.45+10,y+6,fmt(total),17,700)
    xx=x+20*7.45
    line(xx,255,xx,579,'white','none')
    line(xx,255,xx,579,goal,'4 3')
line(42,602,1205,602,'#d7dfe1')
label(42,638,'Iedere balk verdeelt de totale generatietijd over 635 uitgegeven tokens. De cijfers rechts zijn milliseconden.',17)
label(42,670,'Blauw omvat ook verificatie, tokenkeuze en het vastleggen van scores. Alleen de voorspeller is apart gemeten.',17)
label(42,701,'De kosten van afgewezen voorstellen tellen mee. De prompt en het laden van de modellen vallen buiten de meting.',17)
s.append('</svg>')
(o/'Tijd.svg').write_text('\n'.join(s)+'\n')
