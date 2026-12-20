"""Generate readable comparisons from the verified records (run verify.py first)."""
from pathlib import Path
import os,json
from html import escape
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
models={'q4':'Qwen3.5-4B','q9':'Qwen3.5-9B'}
labels={'phase20':'Fase 20, historisch','phase19':'Fase 19, historisch','stock-clean':'llama.cpp','plus-clean':'Fase 20, herhaald','new-clean':'Fase 21'}
depths=['8192','16384']
def nl(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def perc(x):return ('+' if x>0 else '')+nl(x,1)+'%'
def num(x):return f'{x:,}'.replace(',','.')
def group(k):return (['phase20','stock-clean','plus-clean','new-clean'] if k=='q4' else ['phase19','stock-clean','new-clean'])
def row(label,depth,v):
    return f"{label:21} {int(depth)//1024:>2}K  {nl(v['tps']):>6}  {nl(v['http_tps']):>6}  {v['http_above50']}/{v['requests']}    {nl(v['prompt_ms'],0):>4}   {nl(v['other_ms'],0):>4}   {nl(v['wall_ms'],0):>4}"
header='Profiel               Diepte   Gen    API   ≥50   Vraag  Rest  Totaal'
text=['Fase 21   |   GTX 1070   |   Q4_0   |   llama.cpp b13525','='*69,'',
'Gen en API zijn gewogen snelheden in tokens/s. Gen telt vanaf token 2.',
'API omvat de volledige lokale HTTP-aanvraag met ingelezen achtergrond.',
'≥50 telt de aanvragen die over de hele duur minstens 50 tokens/s halen.',
'De laatste drie kolommen zijn gemiddelde milliseconden per verzoek.',
'Vraag omvat het eerste token. Rest omvat de tijd buiten de gerapporteerde',
'prompt- en generatietijd, inclusief de lokale client en server.',
'Alle snelheden hieronder zijn zonder scorelogging gemeten.','']
for k,model in models.items():
    text.extend([model+'   |   /completion   |   128 tokens',header])
    for d in depths:
        for key in group(k):text.append(row(labels[key],d,m[k][key][d]))
        v=m[k]['new-clean'][d]
        for ref in (['stock-clean','plus-clean'] if k=='q4' else ['stock-clean']):
            text.append('  Winst t.o.v. '+labels[ref]+'    Gen '+perc(v['tps_vs_'+ref])+'    API '+perc(v['http_tps_vs_'+ref]))
        text.append('  Fase 21 per aanvraag    '+'  '.join(map(nl,v['http_rates'])))
        text.append('')
    a=m[k]['new']['trace']
    text.append('Gelijke FP32-scores   '+num(a['scores'])+'   |   correcte controles   '+str(m[k]['new-clean']['correct'])+'/17')
    text.append('')
for n in ('128','512'):
    text.extend(['Qwen3.5-4B   |   /v1/chat/completions   |   limiet '+n+' tokens',header])
    for d in depths:
        for phase,label in [('stock','llama.cpp'),('plus','Fase 20'),('new','Fase 21')]:
            v=m['q4'][phase+'-chat-clean'][d][n]
            text.append(row(label,d,v))
        text.append('  Geleverde tokens in deze reeks per profiel    '+str(v['tokens']))
        text.append('')
text.extend(['Gelijke FP32-scores in de afzonderlijke chatproef   '+num(m['q4']['new-chat']['trace']['scores']),'','Temperatuur en minimaal vrij videogeheugen in alle snelheidstests'])
for k in models:
    for key,v in m[k].items():
        if key.endswith('-clean'):
            text.append(f"{k+'-'+key:24} {v['temp']:2} °C    {v['free']:4} MiB   thermische vertraging {v['thermal_us']} µs")
(o/'Metingen.txt').write_text('\n'.join(text)+'\n')
out=[]
for k,model in models.items():
    out.extend([model,'='*36,''])
    for line in (o/'raw'/(k+'-new-clean.jsonl')).read_text().splitlines():
        r=json.loads(line)
        title=r.get('query',r['name'])
        out.extend([str(r['depth'])+'  |  '+title,r['text']])
        if 'expected' in r:out.append('Verwacht   '+r['expected']+('   ✓' if r['ok'] else '   ✗'))
        out.append('')
(o/'Antwoorden.txt').write_text('\n'.join(out)+'\n')
# Keep a shared zero origin and label every observation directly.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="780" viewBox="0 0 1000 780" font-family="DejaVu Sans, sans-serif" fill="#16293a">',
     '<rect width="1000" height="780" fill="#f7fafb"/>']
def label(x,y,t,size=17,weight=400,color='#16293a',align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(t)}</text>')
label(42,48,'Hoe snel is het volledige API-verzoek?',31,700)
label(42,83,'GTX 1070   /   Q4_0   /   128 antwoordtokens   /   gemiddelde over vijf vragen per reeks',17)
x0=290;scale=10.6
for v in [0,10,20,30,40,50,60]:
    x=x0+scale*v
    c='#af4925' if v==50 else '#b9c9cf'
    svg.append(f'<path d="M{x} 138 V696" stroke="{c}" stroke-dasharray="4 4"/>')
    label(x,126,str(v),16,600,'#af4925' if v==50 else '#466073','middle')
for i,(k,d) in enumerate([(k,d) for k in models for d in depths]):
    y=163+147*i
    label(42,y,models[k]+'  ·  '+str(int(d)//1024)+'K',19,700)
    for j,key in enumerate(group(k)[1:]):
        v=m[k][key][d]['http_tps']
        z=y+17+32*j
        color={'stock-clean':'#7893aa','plus-clean':'#385884','new-clean':'#00796a'}[key]
        label(42,z+15,labels[key],16)
        svg.append(f'<rect x="{x0}" y="{z}" width="{v*scale:.2f}" height="19" rx="3" fill="{color}"/>')
        label(x0+v*scale+8,z+16,nl(v),16,700,color)
label(42,727,'Tokens per seconde via /completion, met ingelezen achtergrond. De stippellijn bij 50 is het doel.',16)
label(42,755,'Fase 20 bevatte geen 9B-profiel. De afzonderlijke OpenAI-chatproef staat in Metingen.txt.',16)
(o/'Snelheid.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
