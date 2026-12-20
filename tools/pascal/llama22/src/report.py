"""Run verify.py first. Only the runs without score logging determine performance."""
from pathlib import Path
import os,json
from html import escape
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
models={'q4':'Qwen3.5-4B','q9':'Qwen3.5-9B'}
labels={'stock-clean':'llama.cpp','p21-clean':'Fase 21','p22-clean':'Fase 22'}
colors=['#8193a6','#355583','#007868']
def nl(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def perc(x):return ('+' if x>0 else '')+nl(x,1)+'%'
def num(x):return f'{x:,}'.replace(',','.')
text=['Fase 22   |   GTX 1070   |   Q4_0   |   OpenAI-chat via llama.cpp b13525','='*81,'',
'Gen en API zijn gewogen snelheden in tokens/s. Gen telt vanaf token 2.',
'API omvat de volledige lokale HTTP-aanvraag met ingelezen achtergrond.',
'≥50 telt de aanvragen die over de hele duur minstens 50 tokens/s halen.',
'De laatste drie kolommen zijn gemiddelde milliseconden per verzoek.',
'Vraag omvat het eerste token. Rest omvat de tijd buiten de gerapporteerde',
'prompt- en generatietijd, inclusief de lokale client en server.',
'Alle snelheden hieronder zijn zonder scorelogging gemeten.',
'Voor 4B zijn de twee runs van fase 21 en 22 samengevoegd. De tweede',
'run had de omgekeerde volgorde. Standaard llama.cpp en 9B zijn één',
'keer per profiel gemeten.','']
for k,model in models.items():
    text.extend([model,'-'*len(model)])
    for d in ('8192','16384'):
        for n in ('128','64','32'):
            text.append(f'{int(d)//1024}K   |   {n} antwoordtokens')
            text.append('Profiel      Invoer herberekend     Gen     API   ≥50   Vraag   Rest   Totaal')
            for key,label in labels.items():
                v=m[k][key][d][n]
                counts=','.join(str(q)for q in v['input_tokens'])
                text.append(f"{label:13} {counts:<19} {nl(v['tps']):>6}  {nl(v['http_tps']):>6}  {v['http_above50']}/{v['requests']}    {nl(v['prompt_ms'],0):>4}   {nl(v['other_ms'],0):>4}    {nl(v['wall_ms'],0):>4}")
                if 'run_tps' in v:
                    text.append('  API per ronde    '+' / '.join(map(nl,v['run_tps'])))
            for ref in ('stock-clean','p21-clean'):
                text.append('  Fase 22 t.o.v. '+labels[ref]+'    Gen '+perc(v['tps_vs_'+ref])+'    API '+perc(v['http_tps_vs_'+ref]))
            text.append('  Fase 22 per aanvraag    '+'  '.join(map(nl,v['http_rates'])))
            text.append('')
    a=m[k]['p22']['trace']
    text.append('Gelijke FP32-scores   '+num(a['scores'])+'   |   '+num(a['rows'])+' volledige rijen')
    text.append('')
text.extend(['Tijdsbudget voor 50 tokens/s met 4B in fase 22',
             'Tijden in ms per antwoord. De ruimte is het budget voor de hele aanvraag',
             'min de gemeten generatietijd na het eerste token. De uitgave omvat de',
             'vraag, het eerste token en alle overige kosten van de API.',
             'Context    Tokens   Budget   Generatie   Ruimte   Uitgave   Marge'])
for d in ('8192','16384'):
    for n in ('32','64','128'):
        v=m['q4']['p22-clean'][d][n]
        total=int(n)*20
        decode=v['predicted_ms']
        spent=v['wall_ms']-decode
        text.append(f"{int(d)//1024:>2}K        {n:>5}   {total:>6}     {decode:>7.0f}   {total-decode:>6.0f}   {spent:>7.0f}    {total-v['wall_ms']:>+4.0f}")
text.extend(['','Temperatuur en minimaal vrij videogeheugen in de snelheidstests'])
for k in models:
    for key in labels:
        v=m[k][key]
        text.append(f"{k+'-'+key:24} {v['temp']:2} °C    {v['free']:4} MiB   thermische vertraging {v['thermal_us']} µs")
(o/'Metingen.txt').write_text('\n'.join(text)+'\n')
out=[]
for k,model in models.items():
    out.extend([model,'='*36,''])
    for line in (o/'raw'/(k+'-p22-chat-clean.jsonl')).read_text().splitlines():
        r=json.loads(line)
        out.extend([str(r['depth'])+'  |  '+r['name']+'  |  '+str(r['limit'])+' tokens',r['text'],''])
(o/'Antwoorden.txt').write_text('\n'.join(out)+'\n')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="772" viewBox="0 0 1040 772" font-family="DejaVu Sans, sans-serif" fill="#16293a">',
     '<rect width="1040" height="772" fill="#f7fafb"/>']
def label(x,y,t,size=17,weight=400,color='#16293a',align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(t)}</text>')
label(42,48,'Korte antwoorden via de chat-API',31,700)
label(42,81,'GTX 1070    /    Q4_0    /    tokens per seconde over het hele verzoek',17)
for j,(key,name) in enumerate(labels.items()):
    x=42+j*165
    svg.append(f'<rect x="{x}" y="106" width="21" height="12" rx="2" fill="{colors[j]}"/>')
    label(x+30,118,name,16)
for i,(k,d) in enumerate([(k,d) for k in models for d in ('8192','16384')]):
    x=42+(i%2)*506;y=165+(i//2)*268
    label(x,y,models[k]+'  ·  '+str(int(d)//1024)+'K',20,700)
    for z in [0,25,50]:
        a=x+64+6.6*z
        c='#b44825' if z==50 else '#8a9ba8'
        svg.append(f'<path d="M{a} {y+30} v195" stroke="{c}" stroke-dasharray="4 4"/>')
        label(a,y+22,str(z),14,600,c,'middle')
    for b,n in enumerate(('32','64','128')):
        yy=y+37+65*b
        label(x,yy+29,n,16,600)
        for j,key in enumerate(labels):
            v=m[k][key][d][n]['http_tps']
            w=6.6*v
            svg.append(f'<rect x="{x+64}" y="{yy+j*17}" width="{w:.2f}" height="12" rx="2" fill="{colors[j]}"/>')
            svg.append(f'<rect x="{x+68+w:.2f}" y="{yy+j*17-1}" width="46" height="15" fill="#f7fafb"/>')
            label(x+70+w,yy+j*17+11,nl(v),13,700,colors[j])
label(42,717,'Links staat het aantal antwoordtokens. De rode lijn markeert het doel van 50 tokens/s.',16)
label(42,744,'Per ronde 3 × 128, 1 × 64 en 1 × 32 tokens. Voor 4B zijn fase 21 en 22 tweemaal gemeten.',16)
(o/'Snelheid.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
