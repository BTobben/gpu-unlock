"""Small, standalone SVG from the verified rates. No external fonts or assets."""
import sys,csv,html
from pathlib import Path
o=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
rates={(r['test'],r['variant']):float(r['aggregate'] if r['test'].isdigit() else r['median']) for r in csv.DictReader((o/'rates.csv').open())}
b=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="756" viewBox="0 0 1040 756">','<rect width="1040" height="756" fill="#f3f6f7"/>']
ink='#102f44';sub='#486276'
def label(x,y,t,size=17,weight=400,color=ink,anchor='start'):
    b.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(t)}</text>')
def line(x,y,x2,y2,c,d=''):
    b.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{c}" stroke-dasharray="{d or "none"}" fill="none"/>')
def rect(x,y,w,h,c,r=3):
    b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
label(44,45,'GTX 1070     /     FASE 6     /     QWEN2.5-7B-INSTRUCT     •     Q4_0',16,700,sub)
label(42,94,'Hoe snel genereert de GTX 1070 tekst?',36,700)
label(44,129,'Tokens per seconde bij een lege en bij een gevulde KV-cache. Hoger is sneller.',19,400,sub)
rect(32,155,976,492,'white',14)
colors=['#667d9e','#324f72','#028473']
for i,t in enumerate(['Vulkan','CUDA','CUDA fase 6']):
    x=[60,225,370][i];rect(x,181,20,16,colors[i]);label(x+29,196,t,17,600)
label(976,196,'Doel  50 tokens/s',16,600,'#995129','end')
x0=259;s=14
for tick in range(0,51,10):
    x=x0+s*tick
    line(x,238,x,622,'#d7e1e6' if tick!=50 else '#b96032','5,4' if tick==50 else '')
    label(x,227,str(tick),14,500,sub,'middle')
for j,(k,kv,desc) in enumerate([('tg64','','Kort · TG64'),('8192','f16','8K · F16'),('8192','q8_0','8K · Q8_0'),('16384','f16','16K · F16'),('16384','q8_0','16K · Q8_0')]):
    y=241+j*77
    label(60,y+37,desc,19,600)
    for i,w in enumerate(['vulkan','cuda','phase6']):
        v=rates[k,w+('-'+kv if kv else '')]
        rect(x0,y+21*i,s*v,15,colors[i],2)
        label(x0+s*v+8,y+13+21*i,f'{v:.2f}'.replace('.',','),15,600,colors[i])
    if j in [0,2]:line(54,y+69,977,y+69,'#d7e1e6')
label(44,684,'Kort toont de mediaan van 8 metingen. Bij 8K en 16K begint de meting na 8.192 of 16.384 tokens.',16,400,sub)
label(44,711,'Per diepte zijn 128 tokens gemeten in twee blokken. F16 en Q8_0 beschrijven alleen de KV-cache.',16,400,sub)
label(44,738,'llama.cpp b13525     /     NVIDIA 580.142     /     29 van 29 lagen op de GPU',15,600,ink)
(o/'Vergelijking.svg').write_text('\n'.join(b+['</svg>']))
