"""Generate a static figure directly from raw-derived rates and quality scores."""
import json,os
from pathlib import Path
o=Path(os.environ['O'])
m={(r['run'],r['depth']):r for r in json.loads((o/'summary.json').read_text())['pooled']}
order=[('stock','llama.cpp'),('fase11','Fase 11'),('fase12-dense-ungated','Alleen KV-mix'),('fase12-dense','Dense'),('fase12-balanced','Balanced'),('fase12-fast','Fast'),('fase12-focus','Focus')]
rows=[p for p in order if (p[0],16384) in m]
fmt=lambda x:f'{x:.2f}'.replace('.',',')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="708" viewBox="0 0 1250 708" role="img" aria-labelledby="t"><title id="t">GTX 1070 • snelheid en juiste antwoorden per contextlengte</title><rect width="1250" height="708" fill="#fafbfa"/>']
def label(x,y,t,size=18,bold=400,c='#172e3b',anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>')
def line(x,y,x1,y1,color,dash='none'):
    s.append(f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
label(44,42,'GTX 1070    /    FASE 12    ·    QWEN2.5-7B-INSTRUCT    ·    Q4_0',16,700,'#346579')
label(44,91,'Snelheid en antwoorden op documentvragen',35,700)
label(44,126,'Balken tonen de generatiesnelheid in tokens per seconde. De score telt juiste antwoorden op zeven vragen.',19,400,'#465e6c')
for j,d in enumerate([8192,16384]):
    x=253+j*498
    label(x,180,'8.192 tokens' if j==0 else '16.384 tokens',23,700)
    label(x+409,180,'Goed',17,700,'#465e6c','middle')
    for n in [0,25,50]:
        xx=x+n*6.4
        line(xx,221,xx,579,'#ac5427' if n==50 else '#d7dfe1','5 4' if n==50 else 'none')
        label(xx,211,'Doel 50' if n==50 else str(n),15,600,'#ac5427' if n==50 else '#465e6c','middle')
    for k,(key,name) in enumerate(rows):
        y=248+k*51
        a=m[key,d];v=a['tps'];score=min(a['exact_per_run'])
        c='#667f97' if k<2 else '#097961' if score==7 else '#b4562e'
        if j==0:label(44,y+7,name+(' *' if a['repetitions']==2 else ''),19,600 if k>=2 else 400)
        end=x+v*6.4
        s.append(f'<rect x="{x}" y="{y-13}" width="{v*6.4:.2f}" height="26" rx="3" fill="{c}"/>')
        label(end-9,y+6,fmt(v),17,700,'#ffffff','end')
        label(x+409,y+7,f'{score}/7',19,700,'#097961' if score==7 else '#a84726','middle')
line(44,602,1204,602,'#d7dfe1')
label(44,637,'Drie Nederlandse schrijfopdrachten per run, zonder inleestijd. * Twee runs, samengevoegd op basis van tijd.',17)
label(44,671,'De score toont het laagste aantal juiste antwoorden per run. De drie extra vragen bij 16K staan in het verslag.',17,400,'#465e6c')
s.append('</svg>')
(o/'Snelheid.svg').write_text('\n'.join(s)+'\n')
