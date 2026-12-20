"""Generate the comparison chart from the measurements, without extra dependencies."""
from pathlib import Path
import csv,html,sys
o=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
a={(x['model'],x['test']):x for x in csv.DictReader((o/'results.csv').open())}
if not a:raise SystemExit('Run results.py first')
def fmt(n,d=2):return f'{float(n):.{d}f}'.replace('.',',')
W=1190
g=[]
def text(x,y,l,size=17,anchor='start',color='#173745',bold=False):
 g.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{html.escape(l)}</text>')
def line(x,y,z,t,c='#d8e2e4',width=1):
 g.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{t}" stroke="{c}" stroke-width="{width}"/>')
def rect(x,y,w,h,c,rad=4):
 g.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}"/>')
colors=['#546b7e','#6c63aa','#007662']
fields=['stock','phase4','phase5']
text(42,54,'GTX 1070   /   Tekstgeneratie op 7B',32,bold=True)
text(43,87,'llama.cpp b13525   ·   Eén gebruiker   ·   Snelheid in tokens per seconde',19,color='#566e79')
for j,v in enumerate(['Standaard','Fase 4','Fase 5']):
 rect(45+174*j,112,22,14,colors[j]);text(75+174*j,125,v)
text(1140,125,'Winst van fase 5 t.o.v. standaard',16,'end','#566e79')
y=166
def section(title,entries,subtitle):
 global y
 entries=[(label,a[(k,t)]) for label,k,t in entries if (k,t) in a]
 if not entries:return
 rect(25,y-22,1140,44,'#e5eef0',6)
 text(43,y+7,title,20,bold=True)
 for j,v in enumerate(['Basis','Fase 4','Fase 5','Winst']):
  text([815,916,1017,1136][j],y+6,v,16,'end',colors[min(2,j)],True)
 y+=46
 text(43,y,subtitle,15,color='#516a76')
 y+=34
 for label,r in entries:
  text(43,y+4,label,17,bold=True)
  for j,key in enumerate(fields):
   v=float(r[key]);rect(306,y-17+j*12,7.35*v,9,colors[j],2)
   text([815,916,1017][j],y+5,fmt(v),18,'end',colors[j],j==2)
  delta=float(r['gain_stock_pct'])
  text(1136,y+5,('+' if delta>0 else '')+fmt(delta,1)+'%',18,'end',colors[2] if delta>=0 else '#ae4629',True)
  line(42,y+29,1145,y+29);y+=59
 y+=13
section('Qwen2.5-7B-Instruct',[(q+'   ·   '+str(n)+' tokens','7B-Q'+q[1],'tg'+str(n)) for q in ['Q4_K_M','Q5_K_M'] for n in [64,128]],'Lege context. Zes waarnemingen bij 64 tokens, drie bij 128 tokens per versie.')
section('Gevulde context  /  Qwen2.5',[(q+'   ·   '+label,'7B-Q'+q[1],test) for q in ['Q4_K_M','Q5_K_M'] for label,test in [('2.048','d2048'),('4.096','d4096'),('4.096  KV Q8','kv4096')]],'Twee reeksen van 64 tokens. De KV-cache is F16, behalve bij KV Q8 met Q8_0 en expliciete Flash Attention.')
section('Andere modellen',[(name+'   ·   Q'+str(i)+'_K_M',k+'-Q'+str(i),'tg64') for k,name in [('Mistral','Mistral v0.3'),('DeepSeek','R1-Distill-Qwen')] for i in [4,5]],'Drie reeksen van 64 tokens. Fase 4 valt voor Mistral terug op standaard llama.cpp.')
section('Andere gewichten  /  Qwen2.5',[(q,'7B-'+k,'tg64') for k,q in [('Q40','Q4_0'),('Q3','Q3_K_M'),('IQ4','IQ4_XS'),('Q8','Q8_0  ·  deels op CPU')]],'Drie reeksen van 64 tokens. De kleinere formaten zijn geen garantie voor hogere snelheid of gelijke kwaliteit.')
text(43,y+4,'Alle balken beginnen bij nul en gebruiken dezelfde schaal. Alleen volledige metingen na de herstart zijn opgenomen.',15,color='#516a76')
h=y+34
(o/'Vergelijking.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}"><rect width="100%" height="100%" fill="#fbfcfc"/>'+''.join(g)+'</svg>\n')
