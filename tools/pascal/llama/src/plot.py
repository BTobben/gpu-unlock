"""Vector chart from the stored tables. Plot the same policy for all five prompts."""
from pathlib import Path
import csv,sys,html,math
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def read(n):
    with (o/n).open() as f:return list(csv.DictReader(f))
a={x['method']:x for x in read('comparison.csv')}
m=sys.argv[2] if len(sys.argv)>2 else 'nw3'
v=read('verification.csv')
for x in read('holdout.csv'):
    r=a[x['method']]
    for name in ('brood','markt','muziek'):r[name]=x[name]
    r['extra']=x['pooled']
def fmt(x,d=2):return f'{float(x):.{d}f}'.replace('.',',')
ink='#102f43';muted='#496171';green='#007960';orange='#b45019';blue='#4275a0';silver='#849ba9';white='#fff'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="1330" viewBox="0 0 1160 1330" role="img"><title>Fase 9 op de GTX 1070. Acht Nederlandse teksten en de kosten van verificatie</title>']
def rect(x,y,w,h,fill,r=0):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def text(x,y,t,z=19,c=ink,w=400,align='start'):
    s.append(f'<text font-family="DejaVu Sans,sans-serif" font-size="{z}" fill="{c}" x="{x}" y="{y}" font-weight="{w}" text-anchor="{align}">{html.escape(str(t))}</text>')
def line(x,y,x2,y2,c,style='none'):s.append(f'<path d="M{x} {y} L{x2} {y2}" fill="none" stroke="{c}" stroke-width="1.5" stroke-dasharray="{style}"/>')
rect(0,0,1160,1330,'#eff4f5');rect(0,0,1160,136,ink)
text(45,42,'GTX 1070    /    FASE 9    /    QWEN2.5–7B–INSTRUCT   Q4_0',17,'#90dacc',700)
text(43,96,'Hoe snel schrijft de kaart gewone tekst?',40,white,700)
rect(28,154,1104,874,white,14)
text(52,195,'Tokens per seconde tijdens generatie',25,ink,700)
for x,t,c in [(54,'Standaard direct',silver),(321,'Fase 8 direct',blue),(537,'Fase 9 adaptief',green)]:
    rect(x,220,17,17,c,3);text(x+25,235,t,18)
for x,t in [(890,'Standaard'),(990,'Fase 8'),(1098,'Fase 9')]:text(x,275,t,16,muted,700,'end')
x0=268;step=8.38
for i in [0,10,20,30,40,50,60]:
    x=x0+i*step
    text(x,275,i,16,orange if i==50 else muted,700 if i==50 else 400,'middle')
    line(x,286,x,681,'#dde6e8');line(x,730,x,999,'#dde6e8')
for i,(k,t) in enumerate([('prompt','Windmolen'),('koffie','Koffiegeur'),('trein','Treinverhaal'),('brief','Bedankmail'),('stad','Stadswarmte'),('pooled','Eerste vijf samen'),('brood','Broodkorst'),('markt','Marktreportage'),('muziek','Muziek'),('extra','Extra drie samen')]):
    y=300+i*66+(46 if i>=6 else 0)
    if i in [5,9]:line(47,y-10,1106,y-10,'#b7c8ce')
    text(53,y+29,t,20,ink,700 if i in [5,9] else 400)
    for j,(b,c,x) in enumerate([('s00',silver,890),('p00',blue,990),(m,green,1098)]):
        r=float(a[b][k]);rect(x0,y+15*j,r*step,11,c,2)
        text(x,y+29,fmt(r),19,green if j==2 else ink,700 if i in [5,9] or j==2 else 400,'end')
line(x0+50*step,286,x0+50*step,681,orange,'5 4')
line(x0+50*step,730,x0+50*step,999,orange,'5 4')
text(53,718,'EXTRA CONTROLE     /     DRIE NIEUWE VRAGEN MET DEZELFDE INSTELLINGEN',16,muted,700)
rect(28,1044,1104,209,white,14)
text(52,1083,'Verificatietijd per blok',24,ink,700)
text(52,1115,'Mediaan in milliseconden. Korter is sneller.',17,muted)
for i,x in enumerate(v[1:]):
    p=55+i*357
    text(p,1154,x['width']+' tokens',19,ink,700)
    text(p,1194,fmt(x['phase8_ms'])+' → '+fmt(x['phase9_ms'])+' ms',22,green,700)
    text(p,1228,fmt(x['time_saved_pct'],1)+'% minder tijd dan fase 8',16,muted)
text(40,1285,'Elke tekst levert 127 gemeten tokens op na het eerste token. De totaalsnelheid weegt de generatietijd mee.',17,muted)
text(40,1312,'Fase 9 gebruikt drie runs per hoofdvraag en één per extra vraag. De oranje lijn markeert 50 tokens/s.',17,muted)
s.append('</svg>');(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')
