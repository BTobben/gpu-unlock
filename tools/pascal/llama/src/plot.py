"""Render the existing benchmark tables as a single vector chart."""
import csv,sys,math
from pathlib import Path
from html import escape
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def data(f):
    with (o/f).open() as h:return list(csv.DictReader(h))
a={(str(x['tokens']),x['backend']):float(x['median']) for x in data('generation.csv') if x['test']=='series'}
b={(x['task'],x['method']):float(x['median']) for x in data('spec-summary.csv')}
groups=[('TG256  ·  DIRECT',[('Standaard CUDA',a['256','cuda'],0),('Fase 7',a['256','phase7'],1),('Fase 8',a['256','phase8'],2)])]
for task,label in [('prompt','NEDERLANDSE UITLEG'),('code','PYTHON-CODE'),('records','HERHALENDE LIJST')]:
    k='d1' if task=='code' else 'l3'
    technique='Qwen 0,5B × 1' if task=='code' else 'Tekst × 3'
    groups.append((label, [('Fase 8 direct',b[task,'p8'],2),('Fase 8 + '+technique,b[task,'f'+k],4),('CUDA + '+technique,b[task,'s'+k],0)]))
W=1080;H=1025
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title"><title id="title">Fase 8 op de GTX 1070. Snelheid per type uitvoer in tokens per seconde</title>']
def rect(x,y,w,h,fill,r=0):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def text(x,y,t,size=19,color='#142e40',weight=400,anchor='start'):
    s.append(f'<text font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(t))}</text>')
def line(x,y,end,color,dash='none'):
    s.append(f'<path d="M{x} {y} V{end}" fill="none" stroke="{color}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
colors=['#889ba9','#3a6690','#154866','#a85a28','#008570']
rect(0,0,W,H,'#f3f6f7');rect(0,0,W,134,'#112f40')
text(42,40,'GTX 1070     /     FASE 8     /     QWEN2.5–7B–INSTRUCT   Q4_0',17,'#90dacc',700)
text(40,95,'Hoeveel tokens per seconde haalt de kaart?',37,'#ffffff',700)
x=300;step=635/max(80,10*math.ceil(max(v for _,rows in groups for _,v,_ in rows)/10))
for i in [0,20,40,50,60,80]:
    text(x+i*step,173,str(i) if i!=50 else '50',17,'#99471b' if i==50 else '#435e72',700 if i==50 else 400,'middle')
for j,(group,rows) in enumerate(groups):
    y=188+j*179;rect(24,y,1032,167,'#ffffff',10)
    text(43,y+30,group,16,'#466176',700)
    for i in [0,20,40,60,80]:line(x+i*step,y+12,y+155,'#e4ecef')
    for idx,(title,v,cat) in enumerate(rows):
        yy=y+49+idx*38;text(43,yy+17,title,17)
        rect(x,yy,v*step,21,colors[cat],3)
        text(1033,yy+17,f'{v:.2f}'.replace('.',','),19,'#143347',700,'end')
    line(x+50*step,y+6,y+160,'#c16431','5 4')
text(41,935,'TG256 meet 256 losse stappen. De drie teksttaken meten generatie na het eerste token.',18,'#395566')
text(41,967,'Tekst × 3 gebruikt tot drie eerdere tokens. Qwen 0,5B × 1 doet één voorstel per stap.',18,'#395566')
text(41,999,'Elke balk toont de mediaan van 3 runs. CUDA gebruikt de standaardkernels van llama.cpp.',18,'#395566')
s.append('</svg>');(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')
